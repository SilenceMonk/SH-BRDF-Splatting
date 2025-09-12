# Copyright (c) 2020-2022 NVIDIA CORPORATION & AFFILIATES. All rights reserved. 
#
# NVIDIA CORPORATION, its affiliates and licensors retain all intellectual
# property and proprietary rights in and to this material, related
# documentation and any modifications thereto. Any use, reproduction, 
# disclosure or distribution of this material and related documentation 
# without an express license agreement from NVIDIA CORPORATION or 
# its affiliates is strictly prohibited.

import os
import numpy as np
import torch
import nvdiffrast.torch as dr

from . import util
from . import renderutils as ru

######################################################################################
# PBR MOD FIX: The problematic `cubemap_mip` class is completely removed.
# We will use the CUDA-accelerated versions from renderutils instead.
######################################################################################

class EnvironmentLight(torch.nn.Module):
    LIGHT_MIN_RES = 16

    MIN_ROUGHNESS = 0.08
    MAX_ROUGHNESS = 0.5

    def __init__(self, base):
        super(EnvironmentLight, self).__init__()
        self.mtx = None      
        self.base = torch.nn.Parameter(base.clone().detach(), requires_grad=True)
        self.register_parameter('env_base', self.base)
        self.specular = None
        self.diffuse = None

    def xfm(self, mtx):
        self.mtx = mtx

    def clone(self):
        return EnvironmentLight(self.base.clone().detach())

    def clamp_(self, min_val=None, max_val=None):
        self.base.data.clamp_(min_val, max_val)

    def get_mip(self, roughness):
        # Calculates the MIP level for a given roughness.
        # This is used for lookup in the pre-filtered specular MIP chain.
        return torch.where(roughness < self.MAX_ROUGHNESS,
                           (torch.clamp(roughness, self.MIN_ROUGHNESS, self.MAX_ROUGHNESS) - self.MIN_ROUGHNESS) / (self.MAX_ROUGHNESS - self.MIN_ROUGHNESS) * (len(self.specular) - 2),
                           (torch.clamp(roughness, self.MAX_ROUGHNESS, 1.0) - self.MAX_ROUGHNESS) / (1.0 - self.MAX_ROUGHNESS) + len(self.specular) - 2)
        
    def build_mips(self, cutoff=0.99):
        # Only rebuild if the base cubemap has changed.
        
        # if self.specular is not None and self.specular[0].shape == self.base.shape: # cause 
        #      return

        # PBR MOD FIX: Re-implementing MIP generation to match GaussianShader's robust approach.
        
        # 1. Generate a simple MIP chain of the base environment map via averaging.
        # This is for the specular component.
        base_mips = [self.base]
        while base_mips[-1].shape[1] > self.LIGHT_MIN_RES:
            base_mips += [util.avg_pool_nhwc(base_mips[-1], (2,2))]

        # 2. Compute the diffuse component from the roughest MIP level.
        self.diffuse = ru.diffuse_cubemap(base_mips[-1])

        # 3. Pre-filter each specular MIP level for different roughness values.
        # This uses the robust, CUDA-backed `ru.specular_cubemap` function.
        self.specular = []
        for idx in range(len(base_mips)):
            roughness = (idx / (len(base_mips) - 1))
            self.specular += [ru.specular_cubemap(base_mips[idx], roughness, cutoff)]

    def regularizer(self):
        # Regularizer to encourage smoother, less colorful lighting.
        latlong_base = util.cubemap_to_latlong(self.base, [256, 512])
        base_lum = torch.mean(latlong_base, dim=-1) # luminance
        return torch.mean(torch.abs(base_lum[1:, :] - base_lum[:-1, :])) + torch.mean(torch.abs(base_lum[:, 1:] - base_lum[:, :-1]))

    def shade(self, gb_pos, gb_normal, kd, ks, view_pos, specular=True):
        # Detect if we are shading a flat list of points or a screen-space buffer.
        is_flat = len(gb_normal.shape) == 2

        if is_flat:
            # Reshape for nvdiffrast compatibility: [N, C] -> [1, N, 1, C]
            num_points = gb_normal.shape[0]
            if gb_pos is not None:
                gb_pos = gb_pos.view(1, num_points, 1, 3)
            gb_normal = gb_normal.view(1, num_points, 1, 3)
            kd = kd.view(1, num_points, 1, 3)
            ks = ks.view(1, num_points, 1, 3)
        
        wo = util.safe_normalize(view_pos - gb_pos)

        if specular:
            roughness = ks[..., 1:2] # y component
            metallic  = ks[..., 2:3] # z component
            spec_col  = (1.0 - metallic) * 0.04 + kd * metallic
            diff_col  = kd * (1.0 - metallic)
        else:
            diff_col = kd

        reflvec = util.safe_normalize(util.reflect(wo, gb_normal))
        nrmvec = gb_normal
        if self.mtx is not None: # Rotate lookup for camera-space light
            mtx = torch.as_tensor(self.mtx, dtype=torch.float32, device='cuda')
            reflvec = ru.xfm_vectors(reflvec.view(reflvec.shape[0], -1, 3), mtx).view(*reflvec.shape)
            nrmvec  = ru.xfm_vectors(nrmvec.view(nrmvec.shape[0], -1, 3), mtx).view(*nrmvec.shape)

        # Diffuse lookup
        diffuse_light = dr.texture(self.diffuse[None, ...], nrmvec.contiguous(), filter_mode='linear', boundary_mode='cube')
        shaded_col = diffuse_light * diff_col

        if specular:
            # Lookup FG term (Fresnel-Geometric) from precomputed table
            NdotV = torch.clamp(util.dot(wo, gb_normal), min=1e-4)
            fg_uv = torch.cat((NdotV, roughness), dim=-1)
            
            # PBR MOD: Make sure to copy the bsdf_256_256.bin file from nvdiffrec/data/irrmaps
            # into a new directory scene/nvdiffrec/data/irrmaps in your project.
            lut_path = '/content/drive/MyDrive/SH-BRDF-Splatting/scene/NVDIFFREC/irrmaps/bsdf_256_256.bin'
            if not hasattr(self, '_FG_LUT'):
                if not os.path.exists(lut_path):
                    raise FileNotFoundError(f"BRDF LUT not found at {lut_path}. Please copy it from the nvdiffrec repository.")
                self._FG_LUT = torch.as_tensor(np.fromfile(lut_path, dtype=np.float32).reshape(1, 256, 256, 2), dtype=torch.float32, device='cuda')
            
            fg_lookup = dr.texture(self._FG_LUT, fg_uv, filter_mode='linear', boundary_mode='clamp')

            # Roughness adjusted specular env lookup
            miplevel = self.get_mip(roughness)
            spec_light = dr.texture(self.specular[0][None, ...], reflvec.contiguous(), mip=list(m[None, ...] for m in self.specular[1:]), mip_level_bias=miplevel[..., 0], filter_mode='linear-mipmap-linear', boundary_mode='cube')

            # Compute aggregate lighting
            reflectance = spec_col * fg_lookup[..., 0:1] + fg_lookup[..., 1:2]
            shaded_col += spec_light * reflectance

        # Apply ambient occlusion term
        shaded_final = shaded_col * (1.0 - ks[..., 0:1])
        
        if is_flat:
            # Reshape back to flat list [N, C]
            return shaded_final.view(-1, 3)
        else:
            return shaded_final

######################################################################################
# Load and store
######################################################################################

def _load_env_hdr(fn, scale=1.0):
    if not os.path.exists(fn):
        raise FileNotFoundError(f"Environment map not found at {fn}")
    latlong_img = torch.tensor(util.load_image(fn), dtype=torch.float32, device='cuda')*scale
    cubemap = util.latlong_to_cubemap(latlong_img, [512, 512])
    return EnvironmentLight(cubemap)

def load_env(fn, scale=1.0):
    if os.path.splitext(fn)[1].lower() == ".hdr":
        return _load_env_hdr(fn, scale)
    else:
        assert False, "Unknown envlight extension %s" % os.path.splitext(fn)[1]

def save_env_map(fn, light):
    assert isinstance(light, EnvironmentLight), "Can only save EnvironmentLight currently"
    color = util.cubemap_to_latlong(light.base, [256, 512])
    util.save_image_raw(fn, color.detach().cpu().numpy())

######################################################################################
# Create trainable env map with random initialization
######################################################################################

def create_trainable_env_rnd(base_res, scale=0.5, bias=0.25):
    base = torch.rand(6, base_res, base_res, 3, dtype=torch.float32, device='cuda') * scale + bias
    return EnvironmentLight(base)
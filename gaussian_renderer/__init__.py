#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use 
# under the terms of the LICENSE.md file.
#
# For inquiries contact  george.drettakis@inria.fr
#

import torch
import math
from diff_surfel_rasterization import GaussianRasterizationSettings, GaussianRasterizer
from scene.gaussian_model import GaussianModel
from utils.sh_utils import eval_sh
from utils.general_utils import build_rotation
from utils.point_utils import depth_to_normal
import sys

from scene.NVDIFFREC import EnvironmentLight


def render(viewpoint_camera, pc : GaussianModel, pipe, bg_color : torch.Tensor, lgt: EnvironmentLight, scaling_modifier = 1.0, override_color = None):
    """
    Render the scene. 
    
    Background tensor (bg_color) must be on GPU!
    """
 
    # =================================================================================
    # PBR MOD: Step 1 & 2 - Evaluate material properties and shade per Gaussian
    # =================================================================================
    
    # Calculate view direction for each Gaussian
    with torch.no_grad():
         view_dir = pc.get_xyz - viewpoint_camera.camera_center.repeat(pc.get_xyz.shape[0], 1)
         view_dir = view_dir / view_dir.norm(dim=-1, keepdim=True)
    
    # Evaluate view-dependent material properties from SH coefficients
    # The SH coefficients are in "logit" space, so we use sigmoid to map them to [0, 1]
    # PBR MOD FIX: The `_albedo_sh` tensor is already in the correct [N, C, SH_coeffs] format.
    # No transpose is needed.
    albedo = torch.sigmoid(eval_sh(pc.active_sh_degree, pc._albedo_sh, view_dir))
    roughness = torch.sigmoid(eval_sh(pc.active_sh_degree, pc._roughness_sh, view_dir))
    metallic = torch.sigmoid(eval_sh(pc.active_sh_degree, pc._metallic_sh, view_dir))
    
    # roughness = torch.ones_like(albedo[:, :1]) * 0.5
    # metallic = torch.zeros_like(albedo[:, :1]) * 0.0
    

    # Get per-surfel normals from their rotation quaternion (local z-axis)
    normals = build_rotation(pc.get_rotation)[:, :, 2]
    
    # Construct the ARM (Attenuation, Roughness, Metallic) tensor required by nvdiffrec's light shader.
    # We use 0 for ambient occlusion/attenuation for simplicity.
    ks_arm = torch.cat([
        torch.zeros_like(roughness),
        roughness,
        metallic
    ], dim=-1)

    # Shade each Gaussian using the environment light. This performs physically-based
    # diffuse and specular lighting calculations.
    colors_precomp = lgt.shade(
        gb_pos=pc.get_xyz, 
        gb_normal=normals,
        kd=albedo, 
        ks=ks_arm, 
        view_pos=viewpoint_camera.camera_center, 
        specular=True
    )
    
    # Override color if specified (useful for debugging visualizations)
    if override_color is not None:
        colors_precomp = override_color
    
    # =================================================================================
    # PBR MOD: Step 3 - Rasterize the pre-shaded Gaussians
    # =================================================================================
    
    # Create zero tensor. We will use it to make pytorch return gradients of the 2D (screen-space) means
    screenspace_points = torch.zeros_like(pc.get_xyz, dtype=pc.get_xyz.dtype, requires_grad=True, device="cuda") + 0
    try:
        screenspace_points.retain_grad()
    except:
        pass

    # Set up rasterization configuration
    tanfovx = math.tan(viewpoint_camera.FoVx * 0.5)
    tanfovy = math.tan(viewpoint_camera.FoVy * 0.5)

    raster_settings = GaussianRasterizationSettings(
        image_height=int(viewpoint_camera.image_height),
        image_width=int(viewpoint_camera.image_width),
        tanfovx=tanfovx,
        tanfovy=tanfovy,
        bg=bg_color,
        scale_modifier=scaling_modifier,
        viewmatrix=viewpoint_camera.world_view_transform,
        projmatrix=viewpoint_camera.full_proj_transform,
        sh_degree=pc.active_sh_degree,
        campos=viewpoint_camera.camera_center,
        prefiltered=False,
        debug=pipe.debug
    )

    rasterizer = GaussianRasterizer(raster_settings=raster_settings)

    # PBR MOD: The key change is here. We pass the pre-computed PBR colors
    # to the rasterizer and set the spherical harmonics (shs) to None.
    rendered_image, radii, allmap = rasterizer(
        means3D = pc.get_xyz,
        means2D = screenspace_points,
        shs = None,
        colors_precomp = colors_precomp,
        opacities = pc.get_opacity,
        scales = pc.get_scaling,
        rotations = pc.get_rotation,
        cov3D_precomp = None
    )
    
    # Those Gaussians that were frustum culled or had a radius of 0 were not visible.
    # They will be excluded from value updates used in the splitting criteria.
    rets =  {"render": rendered_image,
            "viewspace_points": screenspace_points,
            "visibility_filter" : radii > 0,
            "radii": radii,
    }

    # =================================================================================
    # PBR MOD: Step 4 - Process outputs for geometric regularization (Unchanged from 2DGS)
    # =================================================================================

    render_alpha = allmap[1:2]

    # Get normal map from the rasterizer's direct normal output
    render_normal = allmap[2:5]
    # Transform normal from view space to world space
    render_normal = (render_normal.permute(1,2,0) @ (viewpoint_camera.world_view_transform[:3,:3].T)).permute(2,0,1)
    
    # Get median depth map
    render_depth_median = allmap[5:6]
    render_depth_median = torch.nan_to_num(render_depth_median, 0, 0)

    # Get expected depth map
    render_depth_expected = allmap[0:1]
    render_depth_expected = (render_depth_expected / (render_alpha + 1e-7))
    render_depth_expected = torch.nan_to_num(render_depth_expected, 0, 0)
    
    # Get depth distortion map
    render_dist = allmap[6:7]

    # Pseudo surface attributes for regularization
    surf_depth = render_depth_expected * (1-pipe.depth_ratio) + (pipe.depth_ratio) * render_depth_median
    
    # Compute pseudo surface normal from the depth map for normal consistency loss.
    surf_normal = depth_to_normal(viewpoint_camera, surf_depth)
    surf_normal = surf_normal.permute(2,0,1)
    surf_normal = surf_normal * (render_alpha).detach()

    rets.update({
            'rend_alpha': render_alpha,
            'rend_normal': render_normal,
            'rend_dist': render_dist,
            'surf_depth': surf_depth,
            'surf_normal': surf_normal,
    })

    return rets
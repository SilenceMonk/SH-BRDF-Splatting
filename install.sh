# 安装依赖
pip install ninja open3d mediapy lpips scikit-image tqdm trimesh plyfile opencv-python
pip install submodules/diff-surfel-rasterization submodules/simple-knn
pip install git+https://github.com/NVlabs/nvdiffrast/
# 准备数据
# DRIVE_DATA_PATH="/content/drive/MyDrive/data/nerf-synthetic-dataset/nerf_synthetic" # 输入数据集
# LOCAL_DATA_PATH="/content/data" # 复制数据到本地
# mkdir -p $LOCAL_DATA_PATH
# cp -r $DRIVE_DATA_PATH $LOCAL_DATA_PATH
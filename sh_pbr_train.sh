COLMAP_PATH="/content/drive/MyDrive/data/nerf-synthetic-dataset/nerf_synthetic/lego" # 输入数据集
MODEL_PATH="/content/drive/MyDrive/SH-BRDF-Splatting/output/sh-pbr-lego" # 输出文件夹
python train.py \
    -s $COLMAP_PATH \
    -m $MODEL_PATH \
    -r 2 \
    --iterations 30000 \
    --save_iterations 7000 30000 \
    --lambda_dist 1000 \
    --lambda_normal 0.05 \
    --depth_ratio 1.0 \
    --light_lr 0.0005
# [MobiCom'25] EdgeGaussian: Real-time Free-Viewpoint Video for Mobile VR via Edge-Client Collaborative Neural Rendering
[Zhihui Ke](https://github.com/kkkzh/), Xiaobo Zhou, Yuyang Liu, Zhizhuo Pang, Tie Qiu

[[`Paper`](https://github.com/kkkzh/EdgeGaussian)] [[`Github`](https://github.com/kkkzh/EdgeGaussian)]

## Overview
<p align="left">
<img src="assets/framework.png" width=90% height=90% 
class="center">
</p>

EdgeGaussian is a novel edge-client collaborative framework for real-time FVV rendering. Our approach employs decomposed static-dynamic 4D Gaussian splatting (SD-4DGS) to separately reconstruct static and dynamic components of a scene. We further introduce a hybrid mesh-4DGS neural representation, where static components are modeled as textured meshes for local rendering, while dynamic components are offloaded to edge servers as 4DGS. This decomposition significantly reduces the computational burden on the client device while maintaining high rendering quality. Our testbed experiments demonstrate that Edge-Gaussian achieves up to 128 FPS, outperforming state-of-the-art local rendering methods by 4x and edge rendering methods by 5x.


## Installation
We tested our code on a server with Ubuntu 20.04.6, cuda 11.6
1. Unzip files
```shell
cd thirdparty/gaussian_splatting/submodules
unzip diff-3dsh-rasterization.zip
unzip ours-gaussian-rasterization.zip
unzip pointops2.zip
unzip simple-knn.zip
unzip fused-ssim.zip
```
2. Install conda environment
```shell
conda create -n EdgeGaussian python=3.11
conda activate EdgeGaussian

pip install torch==2.1.1 torchvision==0.16.1 torchaudio==2.1.1 --index-url https://download.pytorch.org/whl/cu118

pip uninstall numpy
pip install numpy==1.26.4

## install pytorch3d
pip install -U iopath
pip install "git+https://github.com/facebookresearch/pytorch3d.git@stable"

pip install git+https://github.com/NVlabs/tiny-cuda-nn/#subdirectory=bindings/torch
pip install git+https://github.com/NVlabs/nvdiffrast.git

pip install opencv-python open3d rich plyfile Pillow natsort kornia omegaconf trimesh tensorboard ffmpeg-python
pip install pymeshlab==2022.2.post2

pip install thirdparty/gaussian_splatting/submodules/diff-3dsh-rasterization
pip install thirdparty/gaussian_splatting/submodules/simple-knn
pip install thirdparty/gaussian_splatting/submodules/pointops2
pip install thirdparty/gaussian_splatting/submodules/ours-gaussian-rasterization
pip install thirdparty/gaussian_splatting/submodules/fused-ssim
```

## Data
1. Download the multi-view video datasets:
**N3DV**: 
https://github.com/facebookresearch/Neural_3D_Video
2. preprocess dataset
```shell
python script/n3v2blender.py --path /root/data/kzh/dataset/N3DV/4dgs_4dsh/cut_roasted_beef --colmap
python script/calc_std.py --path /root/data/kzh/dataset/N3DV/4dgs_4dsh/cut_roasted_beef
```

## Training
You need to modify config files in configs folder, including output_dir, source_path(i.e., dataset path), and model_path
```shell
# Stage1: train static-dynamic decomposition 4d gaussian
ulimit -n 65535
## for high performance
python sd_decom_trainer.py --config configs/cook_spinach_sd.yaml  --deformation_method hex --regularization_type wo --logger wandb
## for stage 2
python sd_decom_trainer.py --config configs/cook_spinach_sd.yaml  --deformation_method hex --regularization_type sdf --logger wandb

# extract static part to mesh
python SD_static_extractor.py --config configs/cook_spinach_sd.yaml --regularization_type sdf --deformation_method hex --exp_name estim01_sdfnorm02_all_1

# Stage2: train gaussian-guided textured mesh
python sd_decom_trainer.py --config configs/cook_spinach_sd.yaml --deformation_method hex --regularization_type refine --exp_name estim01_sdfnorm02_3 --logger wandb

# export textured mesh
python SD_static_extractor.py --config configs/cook_spinach_sd.yaml --regularization_type refine --deformation_method hex --exp_name estim01_sdfnorm02_all_1 --refined_name estim01_sdfnorm02_all_1_1
```
### Tips:
- You can use `fused-ssim` to accelerate training, for example, import fussed-ssim package to replace original ssim function:
```python
import fussed-ssim as ssim
```

## Evaluation
```shell
# Eval static neural mesh with 4DGS
python hy_metric.py --config configs/cook_spinach_sd.yaml --test_type nmgs --deformation_method hex --exp_name estim01_sdfnorm02_all_1 --refined_name estim01_sdfnorm02_all_1_1
```

## Contact
If you have any questions, please feel free to contact me via `kezhihui@tju.edu.cn`.

## Citation
If you find our work helpful, please consider citing:

```bibtex
@inproceedings{ke2025edgegaussian,
  title={EdgeGaussian: Real-time Free-Viewpoint Video for Mobile VR via Edge-Client Collaborative Neural Rendering},
  author={Zhihui Ke, Xiaobo Zhou, Yuyang Liu, Zhizhuo Pang, Tie Qiu},
  booktitle={The 31st Annual International Conference on Mobile Computing and Networking (ACM MOBICOM ’25)},
  year={2025}
}
```

## LICENSE
- Please follow the LICENSE of [3DGS](https://github.com/graphdeco-inria/gaussian-splatting).

## Acknowledgement
- We thank all authors from [3DGS](https://github.com/graphdeco-inria/gaussian-splatting), [SuGaR](https://github.com/Anttwo/SuGaR), and [2DGS](https://github.com/hbb1/2d-gaussian-splatting) for presenting such an excellent work.

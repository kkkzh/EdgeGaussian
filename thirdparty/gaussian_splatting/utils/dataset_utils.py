import os
import torch
from torchvision.utils import save_image
from torch.utils.data import Dataset
from torchvision import datasets
from utils.general_utils import PILtoTorch
from PIL import Image
from kornia import create_meshgrid
import numpy as np

from edgegaussian_scene.cameras import convert_camera_from_gs_to_pytorch3d


class CameraDataset(Dataset):
    
    def __init__(self, viewpoint_stack, white_background, coordinate='colmap', dynamic_mask=None):
        self.viewpoint_stack = viewpoint_stack
        self.p3d_cameras = convert_camera_from_gs_to_pytorch3d(viewpoint_stack, device='cpu')
        self.camera_centers = self.p3d_cameras.get_camera_center()
        self.bg = np.array([1,1,1]) if white_background else np.array([0, 0, 0])

        self.load_image = True
        self.dynamic_mask = dynamic_mask
        # if self.dynamic_mask is not None:
        #     std_num = len(dynamic_mask.keys())
        #     if std_num == 10:
        #         self.std_model = 1
        #     elif std_num == 5:
        #         self.std_model = 2
        #     elif std_num == 1:
        #         self.std_model = 10
        #     else:
        #         raise Exception(f"verify std files failure")

    def set_image_loader(self, load_image):
        self.load_image = load_image

    def __getitem__(self, index):
        viewpoint_cam = self.viewpoint_stack[index]
        p3d_cam = self.p3d_cameras[index]
        if viewpoint_cam.meta_only and self.load_image:
            with Image.open(viewpoint_cam.image_path) as image_load:
                im_data = np.array(image_load.convert("RGBA"))
            norm_data = im_data / 255.0
            arr = norm_data[:,:,:3] * norm_data[:, :, 3:4] + self.bg * (1 - norm_data[:, :, 3:4])
            image_load = Image.fromarray(np.array(arr*255.0, dtype=np.byte), "RGB")
            resized_image_rgb = PILtoTorch(image_load, viewpoint_cam.resolution)
            viewpoint_image = resized_image_rgb[:3, ...].clamp(0.0, 1.0)
            if resized_image_rgb.shape[1] == 4:
                gt_alpha_mask = resized_image_rgb[3:4, ...]
                viewpoint_image *= gt_alpha_mask
            else:
                viewpoint_image *= torch.ones((1, viewpoint_cam.image_height, viewpoint_cam.image_width))
        else:
            viewpoint_image = viewpoint_cam.image
        if self.dynamic_mask is not None:
            # idx = viewpoint_cam.timestamp // self.std_model
            # viewpoint_cam.dynamic_mask = self.dynamic_mask[idx][viewpoint_cam.cam_id]
            viewpoint_cam.dynamic_mask = self.dynamic_mask[viewpoint_cam.cam_id]

        # compute rays in this for saving memory, but needs large shared memory, finally compute in main body
        # ray_o, ray_d = viewpoint_cam.compute_rays()
        # grid = create_meshgrid(self.image_height, self.image_width, normalized_coordinates=False)[0] + 0.5
        # i, j = grid.unbind(-1)
        # pts_view = torch.stack(
        #     [(i - viewpoint_cam.cx) / viewpoint_cam.fl_x, (j - viewpoint_cam.cy) / viewpoint_cam.fl_y, torch.ones_like(i), torch.ones_like(i)], -1)
        # c2w_ = viewpoint_cam.camera_to_worlds.clone()
        # c2w_[:3, 1:3] *= -1
        # pts_world = pts_view @ c2w_.T
        # # directions = pts_world[..., :3] - self.camera_center[None, None, :]
        # directions = pts_world[..., :3]
        # ray_d = directions / torch.norm(directions, dim=-1, keepdim=True)
        # ray_o = viewpoint_cam.camera_center.expand(ray_d.shape)
        # viewpoint_cam.ray_o = ray_o
        # viewpoint_cam.ray_d = ray_d

        return viewpoint_image, viewpoint_cam, p3d_cam
    
    def __len__(self):
        return len(self.viewpoint_stack)

    def get_camera_center(self):
        return self.camera_centers

    @property
    def image_height(self):
        return self.viewpoint_stack[0].image_height

    @property
    def image_width(self):
        return self.viewpoint_stack[0].image_width

    @property
    def camera_fovx(self):
        return self.viewpoint_stack[0].FoVx

    @property
    def camera_fovy(self):
        return self.viewpoint_stack[0].FoVy


class TimeOrderedCameraDataset(Dataset):

    def __init__(self, viewpoint_dict: dict, white_background, coordinate='colmap', dynamic_mask=None):
        self.viewpoint_dict = viewpoint_dict
        self.timestamps = list(viewpoint_dict.keys())
        self.p3d_cameras = {}
        for time, cam_list in viewpoint_dict.items():
            self.p3d_cameras[time] = convert_camera_from_gs_to_pytorch3d(cam_list, device='cpu')
        # self.p3d_cameras = convert_camera_from_gs_to_pytorch3d(viewpoint_stack, device='cpu')
        self.camera_centers = self.p3d_cameras[self.timestamps[0]].get_camera_center()
        self.bg = np.array([1, 1, 1]) if white_background else np.array([0, 0, 0])

        self.dynamic_mask = dynamic_mask

        self.set_timestamp(self.timestamps[0])
        self.load_image = True

    def set_timestamp(self, timestamp):
        self.time_gs_cameras = self.viewpoint_dict[timestamp]
        self.time_p3d_cameras = self.p3d_cameras[timestamp]

    def set_image_loader(self, load_image):
        self.load_image = load_image

    def __getitem__(self, index):
        viewpoint_cam = self.time_gs_cameras[index]
        p3d_cam = self.time_p3d_cameras[index]
        if viewpoint_cam.meta_only and self.load_image:
            with Image.open(viewpoint_cam.image_path) as image_load:
                im_data = np.array(image_load.convert("RGBA"))
            norm_data = im_data / 255.0
            arr = norm_data[:, :, :3] * norm_data[:, :, 3:4] + self.bg * (1 - norm_data[:, :, 3:4])
            image_load = Image.fromarray(np.array(arr * 255.0, dtype=np.byte), "RGB")
            resized_image_rgb = PILtoTorch(image_load, viewpoint_cam.resolution)
            viewpoint_image = resized_image_rgb[:3, ...].clamp(0.0, 1.0)
            if resized_image_rgb.shape[1] == 4:
                gt_alpha_mask = resized_image_rgb[3:4, ...]
                viewpoint_image *= gt_alpha_mask
            else:
                viewpoint_image *= torch.ones((1, viewpoint_cam.image_height, viewpoint_cam.image_width))
        else:
            viewpoint_image = viewpoint_cam.image
        if self.dynamic_mask is not None:
            idx = viewpoint_cam.timestamp // 1
            viewpoint_cam.dynamic_mask = self.dynamic_mask[idx][viewpoint_cam.cam_id]

        return viewpoint_image, viewpoint_cam, p3d_cam

    def __len__(self):
        return len(self.viewpoint_dict[self.timestamps[0]])

    def get_camera_center(self):
        return self.camera_centers

    @property
    def image_height(self):
        return self.viewpoint_dict[self.timestamps[0]][0].image_height

    @property
    def image_width(self):
        return self.viewpoint_dict[self.timestamps[0]][0].image_width

    @property
    def camera_fovx(self):
        return self.viewpoint_dict[self.timestamps[0]][0].FoVx

    @property
    def camera_fovy(self):
        return self.viewpoint_dict[self.timestamps[0]][0].FoVy

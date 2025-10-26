import sys
import os
import torch
import plotly.graph_objs as go
import numpy as np

sys.path.append("./thirdparty/gaussian_splatting")

from .cameras import convert_camera_from_gs_to_pytorch3d
from thirdparty.gaussian_splatting.scene import Scene
from thirdparty.gaussian_splatting.arguments import ModelParams, PipelineParams, OptimizationParams

from helper_train import getrenderpip, getmodel, trbfunction


class DyGaussianSplattingWrapper:
    """Class to wrap original Gaussian Splatting models and facilitates both usage and integration with PyTorch3D.
    """
    def __init__(self, 
                 source_path: str,
                 output_path: str,
                 rgbfunction,
                 pipeline,
                 model_params: ModelParams,
                 pipeline_params: PipelineParams,
                 opt_params: OptimizationParams,
                 iteration_to_load:int=30_000,
                 duration=50,
                 load_gt_images=True,
                 eval_split=False,
                 eval_split_interval=8,
                 ) -> None:
        """Initialize the Gaussian Splatting model wrapper.
        
        Args:
            source_path (str): Path to the directory containing the source images.
            output_path (str): Path to the directory containing the output of the Gaussian Splatting optimization.
            iteration_to_load (int, optional): Checkpoint to load. Should be 7000 or 30_000. Defaults to 30_000.
            model_params (ModelParams, optional): Model parameters. Defaults to None.
            pipeline_params (PipelineParams, optional): Pipeline parameters. Defaults to None.
            opt_params (OptimizationParams, optional): Optimization parameters. Defaults to None.
            load_gt_images (bool, optional): If True, will load all GT images in the source folder.
                Useful for evaluating the model, but loading can take a few minutes. Defaults to True.
            eval_split (bool, optional): If True, will split images and cameras into a training set and an evaluation set. 
                Defaults to False.
            eval_split_interval (int, optional): Every eval_split_interval images, an image is added to the evaluation set. 
                Defaults to 8 (following standard practice).
        """
        self.source_path = source_path
        self.output_path = output_path
        self.loaded_iteration = iteration_to_load

        self.rbfbasefunction = trbfunction
        self.pipeline = pipeline

        # if model_params is None:
        #     model_params = ModelParams()
        # if pipeline_params is None:
        #     pipeline_params = PipelineParams()
        # if opt_params is None:
        #     opt_params = OptimizationParams()

        self.model_params = model_params
        self.pipeline_params = pipeline_params
        self.opt_params = opt_params

        self.GSRenderer, self.GSSetting, self.GRSetting = getrenderpip(pipeline)

        DGSModel = getmodel(self.model_params.model)

        self.gaussians = DGSModel(self.model_params.sh_degree, rgbfunction)
        self.gaussians.trbfslinit = -1 * opt_params.trbfslinit  #
        self.gaussians.preprocesspoints = opt_params.preprocesspoints
        self.gaussians.addsphpointsscale = opt_params.addsphpointsscale
        self.gaussians.raystart = opt_params.raystart

        self.dataset = Scene(self.model_params, self.gaussians, load_iteration=iteration_to_load, duration=duration, loader=self.model_params.loader)  # load dataset

        self.train_cam_list = self.dataset.getTrainCameras().copy()
        self.test_cam_list = self.dataset.getTestCameras().copy()
        self.maxbounds, self.minbounds = self.dataset.getBounds()

        self.train_p3d_cameras = convert_camera_from_gs_to_pytorch3d(self.train_cam_list)
        self.test_p3d_cameras = convert_camera_from_gs_to_pytorch3d(self.test_cam_list)

        train_time_gs_cameras = {}
        train_time_p3d_cameras = {}
        for i in range(duration):
            train_time_gs_cameras[i] = [cam for cam in self.train_cam_list if cam.timestamp == i / duration]
            train_time_p3d_cameras[i] = convert_camera_from_gs_to_pytorch3d(train_time_gs_cameras[i])

        self.train_time_gs_cameras = train_time_gs_cameras
        self.train_time_p3d_cameras = train_time_p3d_cameras

        "The spatial extent of the cameras, computed as the extent of the bounding box containing all camera centers"
        camera_centers = self.train_p3d_cameras.get_camera_center()
        avg_camera_center = camera_centers.mean(dim=0, keepdim=True)
        half_diagonal = torch.norm(camera_centers - avg_camera_center, dim=-1).max().item()
        self.camera_extent = 1.1 * half_diagonal

        # self.training_cameras = CamerasWrapper(self.train_cam_list)
        # self.test_cameras = CamerasWrapper(self.test_cam_list)

    @property
    def device(self):
        with torch.no_grad():
            return self.gaussians.get_xyz.device
    
    @property
    def image_height(self):
        return self.train_cam_list[0].image_height
    
    @property
    def image_width(self):
        return self.train_cam_list[0].image_width

    @property
    def camera_fovx(self):
        return self.train_cam_list[0].FoVx

    @property
    def camera_fovy(self):
        return self.train_cam_list[0].FoVy

    def all_camera_to_worlds(self):
        N = len(self.train_cam_list)
        R = torch.Tensor(np.array([gs_camera.R for gs_camera in self.train_cam_list])).to(self.device)
        T = torch.Tensor(np.array([gs_camera.T for gs_camera in self.train_cam_list])).to(self.device)

        w2c = torch.zeros(N, 4, 4).to(self.device)
        w2c[:, :3, :3] = R.transpose(-1, -2)
        w2c[:, :3, 3] = T
        w2c[:, 3, 3] = 1

        c2w = w2c.inverse()
        c2w[:, :3, 1:3] *= -1
        c2w = c2w[:, :3, :]
        return c2w

    def render_image(
        self,
        gs_cameras,
        camera_indices:int=0,
        return_whole_package=False):
        """Render an image with Gaussian Splatting rasterizer.

        Args:
            nerf_cameras (CamerasWrapper, optional): Set of cameras. 
                If None, uses the training cameras, but can be any set of cameras. Defaults to None.
            camera_indices (int, optional): Index of the camera to render in the set of cameras. 
                Defaults to 0.
            return_whole_package (bool, optional): If True, returns the whole output package 
                as computed in the original rasterizer from 3D Gaussian Splatting paper. Defaults to False.

        Returns:
            Tensor or Dict: A tensor of the rendered RGB image, or the whole output package.
        """
        
        if gs_cameras is None:
            raise ValueError("camera must be provided!")

        render_results = self.GSRenderer(gs_cameras,
                                     self.gaussians,
                                     self.pipeline_params,
                                     torch.zeros(9, device='cuda'),
                                     override_color=None,
                                     basicfunction=self.rbfbasefunction,
                                     GRsetting=self.GSSetting,
                                     GRzer=self.GRSetting)
        
        if return_whole_package:
            return render_results
        else:
            image = render_results["render"]
            return image.permute(1, 2, 0)
    
    def get_gt_image(self, camera_indices:int, to_cuda=False):
        """Returns the ground truth image corresponding to the training camera at the given index.

        Args:
            camera_indices (int): Index of the camera in the set of cameras.
            to_cuda (bool, optional): If True, moves the image to GPU. Defaults to False.

        Returns:
            Tensor: The ground truth image.
        """
        gt_image = self.train_cam_list[camera_indices].original_image
        if to_cuda:
            gt_image = gt_image.cuda()
        return gt_image.permute(1, 2, 0)
    
    def get_test_gt_image(self, camera_indices:int, to_cuda=False):
        """Returns the ground truth image corresponding to the test camera at the given index.
        
        Args:
            camera_indices (int): Index of the camera in the set of cameras.
            to_cuda (bool, optional): If True, moves the image to GPU. Defaults to False.
        
        Returns:
            Tensor: The ground truth image.
        """
        gt_image = self.test_cam_list[camera_indices].original_image
        if to_cuda:
            gt_image = gt_image.cuda()
        return gt_image.permute(1, 2, 0)
    
    # def downscale_output_resolution(self, downscale_factor):
    #     """Downscale the output resolution of the Gaussian Splatting model.
    #
    #     Args:
    #         downscale_factor (float): Factor by which to downscale the resolution.
    #     """
    #     self.training_cameras.rescale_output_resolution(1.0 / downscale_factor)
    
    def generate_point_cloud(self):
        """Generate a point cloud from the Gaussian Splatting model.

        Returns:
            (Tensor, Tensor): The points and the colors of the point cloud.
                Each has shape (N, 3), where N is the number of Gaussians.
        """
        with torch.no_grad():
            points = self.gaussians.get_xyz
            # colors = self.gaussians.get_features[:, 0] * self._C0 + 0.5
            colors = self.gaussians.get_features_dc[:, 0]
            
        return points, colors
    
    def plot_point_cloud(
        self,
        points=None,
        colors=None,
        n_points_to_plot: int = 50000,
        width=1000,
        height=500,
    ):
        """Plot the generated 3D point cloud with plotly.

        Args:
            n_points_to_plot (int, optional): _description_. Defaults to 50000.
            points (_type_, optional): _description_. Defaults to None.
            colors (_type_, optional): _description_. Defaults to None.
            width (int, optional): Defaults to 1000.
            height (int, optional): Defaults to 1000.

        Raises:
            ValueError: _description_

        Returns:
            go.Figure: The plotly figure.
        """
        
        with torch.no_grad():
            if points is None:
                points, colors = self.generate_point_cloud()

            points_idx = torch.randperm(points.shape[0])[:n_points_to_plot]
            points_to_plot = points[points_idx].cpu()
            colors_to_plot = colors[points_idx].cpu()

            z = points_to_plot[:, 2]
            x = points_to_plot[:, 0]
            y = points_to_plot[:, 1]
            trace = go.Scatter3d(
                x=x,
                y=y,
                z=z,
                mode="markers",
                marker=dict(
                    size=3,
                    color=colors_to_plot,  # set color to an array/list of desired values
                    # colorscale = 'Magma'
                ),
            )
            layout = go.Layout(
                scene=dict(bgcolor="white", aspectmode="data"),
                template="none",
                width=width,
                height=height,
            )
            fig = go.Figure(data=[trace], layout=layout)
            # fig.update_layout(template='none', scene_aspectmode='data')

            # fig.show()
            return fig


class FourDSHGaussianSplattingWrapper:
    """Class to wrap original Gaussian Splatting models and facilitates both usage and integration with PyTorch3D.
    """

    def __init__(self,
                 source_path: str,
                 output_path: str,
                 pipeline,
                 model_params: ModelParams,
                 pipeline_params: PipelineParams,
                 opt_params: OptimizationParams,
                 time_ordered=False,
                 duration=[0, 10],
                 gaussian_dim=4,
                 rot_4d=False,
                 force_sh_3d=False,
                 num_pts=300_000,
                 num_pts_ratio=1.0,
                 ) -> None:
        """Initialize the Gaussian Splatting model wrapper.

        Args:
            source_path (str): Path to the directory containing the source images.
            output_path (str): Path to the directory containing the output of the Gaussian Splatting optimization.
            model_params (ModelParams, optional): Model parameters. Defaults to None.
            pipeline_params (PipelineParams, optional): Pipeline parameters. Defaults to None.
            opt_params (OptimizationParams, optional): Optimization parameters. Defaults to None.
        """
        self.source_path = source_path
        self.output_path = output_path

        self.rbfbasefunction = trbfunction

        self.model_params = model_params
        self.pipeline_params = pipeline_params
        self.opt_params = opt_params

        self.GSRenderer, self.GSSetting, self.GRSetting = getrenderpip(pipeline)

        GaussianModel = getmodel(self.model_params.model)

        self.gaussians = GaussianModel(self.model_params.sh_degree, gaussian_dim=gaussian_dim, time_duration=duration, rot_4d=rot_4d,
                              force_sh_3d=force_sh_3d, sh_degree_t=2 if pipeline_params.eval_shfs_4d else 0)

        if not model_params.init_from_pcd:
            ckpt_path = os.path.join(self.output_path, self.model_params.loaded_pth)
            if os.path.exists(ckpt_path):
                (gaussians_params, iteration) = torch.load(ckpt_path)
            else:
                (gaussians_params, iteration) = torch.load(output_path + "/chkpnt_best.pth")
            self.gaussians_params = gaussians_params
            self.iteration = iteration

            self.dataset = Scene(self.model_params, gaussians=self.gaussians, parameters=gaussians_params, num_pts=num_pts, num_pts_ratio=num_pts_ratio,
                                 duration=duration, loader=self.model_params.loader, timeordered=time_ordered)  # load dataset and ckpt
        else:
            self.dataset = Scene(self.model_params, gaussians=None, num_pts=num_pts,
                                 num_pts_ratio=num_pts_ratio,
                                 duration=duration, loader=self.model_params.loader, timeordered=time_ordered)
            self.pcd = self.dataset.pcd
            self.random_pcd = self.dataset.random_pcd

        if not time_ordered:
            self.train_cam_dataset = self.dataset.getTrainCameras()
            self.test_cam_dataset = self.dataset.getTestCameras()
        else:
            self.train_cam_dataset = self.dataset.getTrainCameras(time_ordered=True)
            self.test_cam_dataset = self.dataset.getTestCameras(time_ordered=True)
            self.train_time_p3d_cameras = self.train_cam_dataset.p3d_cameras

            self.timestamps = sorted(self.dataset.timestamps)
            # following are dicts, key is timestamp, value is camera list
            self.train_time_gs_cameras = self.dataset.train_time_cameras
            self.test_time_gs_cameras = self.dataset.test_time_cameras

        "The spatial extent of the cameras, computed as the extent of the bounding box containing all camera centers"
        camera_centers = self.train_cam_dataset.get_camera_center()
        self.camera_centers = camera_centers.cuda()
        # avg_camera_center = camera_centers.mean(dim=0, keepdim=True)
        # half_diagonal = torch.norm(camera_centers - avg_camera_center, dim=-1).max().item()
        # self.camera_extent = 1.1 * half_diagonal
        self.camera_extent = self.dataset.cameras_extent

    @property
    def image_height(self):
        return self.train_cam_dataset.image_height

    @property
    def image_width(self):
        return self.train_cam_dataset.image_width

    @property
    def camera_fovx(self):
        return self.train_cam_dataset.camera_fovx

    @property
    def camera_fovy(self):
        return self.train_cam_dataset.camera_fovy

    # def all_camera_to_worlds(self):
    #     N = len(self.train_cam_dataset)
    #     R = torch.Tensor(np.array([gs_camera.R for gs_camera in self.train_cam_dataset.viewpoint_stack])).to(self.device)
    #     T = torch.Tensor(np.array([gs_camera.T for gs_camera in self.train_cam_dataset.viewpoint_stack])).to(self.device)
    #
    #     w2c = torch.zeros(N, 4, 4).to(self.device)
    #     w2c[:, :3, :3] = R.transpose(-1, -2)
    #     w2c[:, :3, 3] = T
    #     w2c[:, 3, 3] = 1
    #
    #     c2w = w2c.inverse()
    #     c2w[:, :3, 1:3] *= -1
    #     c2w = c2w[:, :3, :]
    #     return c2w

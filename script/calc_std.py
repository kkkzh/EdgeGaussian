import os
import argparse
import numpy as np
import cv2
from PIL import Image as PILImage


def calc_std(frame_path_root, std_path_root, frame_start=0, n_frame=300):
    os.makedirs(std_path_root, exist_ok=True)
    print(frame_path_root)
    for child in os.listdir(frame_path_root):
        if not child.startswith('cam'):
            continue
        frame_path = os.path.join(frame_path_root, child)
        std_path = os.path.join(std_path_root, child)
        frame_paths = sorted([os.path.join(frame_path, fn) for fn in os.listdir(frame_path)])[frame_start:frame_start+n_frame]

        frames = []
        for fp in frame_paths:
            frame = PILImage.open(fp).convert('RGB')
            frame = np.array(frame, dtype=np.float32) / 255.
            frames.append(frame)
        frame = np.stack(frames, axis=0)
        std_map = frame.std(axis=0).mean(axis=-1)
        std_map_blur = (cv2.GaussianBlur(std_map, (31, 31), 0)).astype(np.float32)
        np.save(std_path + '_std1.npy', std_map_blur)
        print(std_path + '_std1.npy')


def calc_std_gs(frame_path_root, std_path_root, reso, frame_start=0, n_frame=300):
    os.makedirs(std_path_root, exist_ok=True)
    print(frame_path_root)
    for cam in range(0, 21):
        cam_id = 'cam' + str(cam).zfill(2)
        std_path = os.path.join(std_path_root, cam_id)

        frames = []
        for frame in range(frame_start, frame_start + n_frame):
            frame_id = str(frame).zfill(4)
            frame_path = os.path.join(frame_path_root, cam_id + '_' + frame_id + '.png')
            if os.path.exists(frame_path):
                frame = PILImage.open(frame_path).convert('RGB')
                downsampled_frame = frame.resize(reso)
                frame = np.array(downsampled_frame, dtype=np.float32) / 255.
                frames.append(frame)

        if len(frames) == 0:
            print(f"camera {cam_id} not exists!")
            pass
        elif len(frames) > 0 and len(frames) != n_frame:
            print("load image error! The number of loaded image is unequal to n_frame")
            break
        else:
            frame = np.stack(frames, axis=0)
            std_map = frame.std(axis=0).mean(axis=-1)
            std_map_blur = (cv2.GaussianBlur(std_map, (31, 31), 0)).astype(np.float32)
            np.save(std_path + '_std.npy', std_map_blur)
            print(std_path + '_std.npy')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("--path", default="", help="input path to the video")
    args = parser.parse_args()
    # root_dir = '/home/kzh/NeRF-dataset/dynamic/N3DV/cook_spinach/'
    # downsample = 2
    # step = int(60)
    # for i in range(0, 300, step):
    #     frame_start = i
    #     n_frames = step
    #     calc_std(os.path.join(root_dir, 'frames' + ('' if downsample == 1.0 else '_{}'.format(int(downsample)))),
    #              os.path.join(root_dir,
    #                           'stds' + ('' if downsample == 1.0 else '_{}'.format(int(downsample))),
    #                           str((i+1)//30),),
    #              frame_start=frame_start, n_frame=n_frames)

    w, h = 2704, 2028
    downsample = 2
    reso = (w // downsample, h // downsample)
    calc_std_gs(os.path.join(args.path, 'images'), os.path.join(args.path, f'stds_{downsample}_all', '0'), reso=reso, frame_start=0, n_frame=300)

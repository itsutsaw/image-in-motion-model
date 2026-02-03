import os
import glob
import random
from PIL import Image
from torch.utils.data import Dataset

class FramesDataset(Dataset):
    def __init__(self, root_dir, transform=None, sequence_len=10):
        """
        Args:
            root_dir (str): path to root folder containing subfolders of frames (one per video).
            transform (callable, optional): Optional transform to be applied on a sample.
            sequence_len (int): number of frames to sample as driving sequence.
        """
        self.root_dir = root_dir
        self.transform = transform
        self.sequence_len = sequence_len

        # List all video folders
        self.video_folders = [os.path.join(root_dir, d) for d in os.listdir(root_dir)
                              if os.path.isdir(os.path.join(root_dir, d))]

    def __len__(self):
        return len(self.video_folders)

    def __getitem__(self, idx):
        video_folder = self.video_folders[idx]
        # List and sort all frames (jpg or png)
        frames = sorted(glob.glob(os.path.join(video_folder, '*.png')))
        if len(frames) == 0:
            raise ValueError(f"No frames found in folder {video_folder}")

        # Source frame: usually the first frame or random
        source_path = frames[0]
        source_img = Image.open(source_path).convert('RGB')

        # Driving frames: sample sequence_len frames randomly or sequentially
        if len(frames) >= self.sequence_len:
            start_idx = random.randint(0, len(frames) - self.sequence_len)
            driving_paths = frames[start_idx : start_idx + self.sequence_len]
        else:
            # If less frames than sequence_len, repeat last frame
            driving_paths = frames + [frames[-1]] * (self.sequence_len - len(frames))

        driving_imgs = [Image.open(p).convert('RGB') for p in driving_paths]

        # Apply transforms if provided
        if self.transform:
            source_img = self.transform(source_img)
            driving_imgs = [self.transform(img) for img in driving_imgs]

        sample = {
            'source': source_img,
            'driving': driving_imgs
        }
        return sample

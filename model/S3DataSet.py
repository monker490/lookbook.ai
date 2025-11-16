import pandas as pd
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms
import smart_open

class CLIPS3Dataset(Dataset):
    """
    Lazy-loading dataset for CLIP fine-tuning.
    - Streams images from S3 on the fly
    - Returns (image_tensor, caption)
    - Windows-compatible for DataLoader with num_workers > 0
    """
    def __init__(self, manifest_path, preprocess=None):
        self.df = pd.read_csv(manifest_path)

        # Default preprocessing: resize + normalize for CLIP
        # self.preprocess = preprocess or transforms.Compose([
        #     transforms.Resize((224, 224)),
        #     transforms.ToTensor(),
        #     transforms.Normalize(mean=(0.5,0.5,0.5), std=(0.5,0.5,0.5))
        # ])
        # self.preprocess = None

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        image_uri = row["image_s3_uri"]
        caption = row["productDisplayName"]

        # Lazy load image from S3 on the fly
        with smart_open.open(image_uri, "rb") as f:
            image = Image.open(f).convert("RGB")

        # # Apply preprocessing
        # image = self.preprocess(image)

        return image, caption

from utils.load_aws_creds import load_aws_session
from transformers import CLIPModel, CLIPProcessor
from PIL import Image
import torch
import clip
import os
from io import BytesIO
import pandas as pd
import boto3
import warnings
from S3DataSet import CLIPS3Dataset
from torch.utils.data import DataLoader
from sklearn.model_selection import train_test_split
from tqdm import tqdm


# Configure your bucket and dataset path
BUCKET_NAME = "lookbooktraining"  # Replace with your actual bucket name
CSV_NAME = "styles.csv"
IMAGES_FOLDER = "fashion_dataset_/images/"
MANIFEST_FILE_NAME = "training_manifest.csv"
CSV_PATH = "fashion_dataset_/styles.csv"
DATASET_PREFIX = "fashion_dataset_/"




class Model_FineTune():
    def __init__(self, model_name, dataset_prefix, bucket_name, csv_path, images_folder):

# Create a boto3 session
        self.session = load_aws_session()

        # Get S3 client and resource
        self.s3_client = self.session.client("s3")
        self.s3_resource = self.session.resource("s3")

        self.model_name = model_name
        self.dataset_prefix = dataset_prefix
        self.bucket_name = bucket_name
        self.csv_path = csv_path
        self.images_folder = images_folder

        self.model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
        self.prcoessor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")

    def verify_dataset(self):
        """
        Verify that the dataset exists and has the expected structure.
        Checks:
        1. styles.csv exists in the bucket
        2. images folder is not empty
        3. Number of images matches number of rows in styles.csv (warning if mismatch)
        """
        # Check if bucket exists
        if self.bucket_name not in [b["Name"] for b in self.s3_client.list_buckets()["Buckets"]]:
            raise ValueError(f"Bucket {self.bucket_name} not found")
        
        csv_path = "fashion_dataset_/styles.csv"
        
        try:
            # Verify the file exists and can be accessed
            self.s3_client.head_object(Bucket=self.bucket_name, Key=csv_path)
            print(f"✓ File is accessible")
        except Exception as e:
            print(f"✗ File found but not accessible: {e}")
            return False

        # Read the CSV to get row count with error handling
        try:
            csv_obj = self.s3_client.get_object(Bucket=self.bucket_name, Key=csv_path)
            
            # Try reading with different encodings and error handling
            csv_data = csv_obj['Body'].read()
            
            # Try reading with error handling
            try:
                df = pd.read_csv(
                    BytesIO(csv_data),
                    encoding='utf-8',
                    on_bad_lines='skip',  # Skip bad lines
                    engine='python'  # Use Python engine for better error handling
                )
            except UnicodeDecodeError:
                # Try with latin-1 encoding
                print("Trying latin-1 encoding...")
                df = pd.read_csv(
                    BytesIO(csv_data),
                    encoding='latin-1',
                    on_bad_lines='skip',
                    engine='python'
                )
            except Exception as e:
                print(f"Error reading CSV: {e}")
                print("Trying with error_bad_lines=False...")
                df = pd.read_csv(
                    BytesIO(csv_data),
                    error_bad_lines=False,
                    engine='python'
                )
            
            csv_rows = len(df)
            print(f"✓ styles.csv contains {csv_rows} rows")
            print(f"✓ CSV has {len(df.columns)} columns: {list(df.columns)[:5]}...")  # Show first 5 columns
            
        except Exception as e:
            print(f"✗ Failed to read CSV: {e}")
            return False
        
        # 2. Check if images folder exists and is not empty
        image_files = self.list_s3_files(self.bucket_name, self.images_folder)
        
        if len(image_files) == 0:
            raise ValueError(f"Images folder is empty at {self.images_folder}")
        
        print(f"✓ Found {len(image_files)} images in {self.images_folder}")
        
        # 3. Check if training manifest exists
        manifest_key = f"{self.dataset_prefix}{MANIFEST_FILE_NAME}"
        try:
            self.s3_client.head_object(Bucket=self.bucket_name, Key=manifest_key)
            manifest_obj = self.s3_client.get_object(Bucket=self.bucket_name, Key=manifest_key)
            manifest_df = pd.read_csv(BytesIO(manifest_obj['Body'].read()))
            manifest_rows = len(manifest_df)
            print(f"✓ Training manifest exists: s3://{self.bucket_name}/{manifest_key}")
            print(f"✓ Training manifest has {manifest_rows} rows")
        except Exception as e:
            print(f"⚠️  Training manifest not found at {manifest_key}")
            manifest_rows = 0
        
        # 4. Compare counts and warn if mismatch
        result = False
        if csv_rows != len(image_files):
            warning_msg = (
                f"⚠️  WARNING: Mismatch detected!\n"
                f"   - Rows in styles.csv: {csv_rows}\n"
                f"   - Images in {IMAGES_FOLDER}: {len(image_files)}\n"
                f"   - Difference: {abs(csv_rows - len(image_files))} items"
            )
            warnings.warn(warning_msg)
            print(warning_msg)
        else:
            result = True
            print(f"✓ Perfect match! {csv_rows} rows in CSV and {len(image_files)} images")
        
        return result
    
    def list_s3_files(self, bucket, prefix=""):
        """List all files in an S3 bucket with a given prefix"""
        files = []
        paginator = self.s3_client.get_paginator('list_objects_v2')
        for page in paginator.paginate(Bucket=bucket, Prefix=prefix):
            if 'Contents' in page:
                for obj in page['Contents']:
                    files.append(obj['Key'])
        return files
    
    def load_image_from_s3(self, s3_key):
        """Load an image directly from S3 into memory"""
        obj = self.s3_client.get_object(Bucket=self.bucket_name, Key=s3_key)
        img_data = obj['Body'].read()
        image = Image.open(BytesIO(img_data))
        return image

    def create_or_read_manifest_file(self, verification_result = False):
        #if this file is availbe in S3, read it, otherwise create it
        if verification_result:
            manifest_file = self.s3_client.get_object(Bucket=self.bucket_name, Key=self.dataset_prefix + MANIFEST_FILE_NAME)

            if manifest_file:
                return pd.read_csv(BytesIO(manifest_file['Body'].read()))
        else:
            return self.create_manifest_file()    


    def create_manifest_file(self):
        
        print("Creating manifest file...")
        
        # 1. Read the CSV metadata
        csv_obj = self.s3_client.get_object(Bucket=self.bucket_name, Key=self.csv_path)
        csv_data = csv_obj['Body'].read()
        
        try:
            df_meta = pd.read_csv(BytesIO(csv_data), encoding='utf-8', on_bad_lines='skip', engine='python')
        except Exception as e:
            raise ValueError(f"Error reading CSV: {e}")
        
        # 2. List all image objects from S3 (using pagination to get ALL files)
        all_files = self.list_s3_files(self.bucket_name, self.images_folder)
        image_files = [f for f in all_files if f.lower().endswith((".jpg", ".png", ".jpeg"))]
        
        if len(image_files) == 0:
            raise ValueError(f"No image files found in prefix {self.images_folder}")
        
        print(f"Found {len(image_files)} image files from S3")

        # 3. Build a dataframe of images
        df_s3 = pd.DataFrame({
            "image_key": image_files,
            "image_filename": [f.split("/")[-1] for f in image_files],
            "image_s3_uri": [f"s3://{self.bucket_name}/{f}" for f in image_files],
        })

        # 4. Merge with metadata - Try to match by image_id (without extension)
        df_s3["image_id"] = df_s3["image_filename"].str.replace(r"\..+$", "", regex=True)

        print(f"\n✓ df_s3 (first 5 rows):")
        print(df_s3.head())
        print(f"\n✓ df_meta (first 5 rows):")
        print(df_meta.head())
        
        print(f"\n✓ df_s3 columns: {list(df_s3.columns)}")
        print(f"✓ df_meta columns: {list(df_meta.columns)}")
        
        # Show data types for debugging
        if 'image_id' in df_s3.columns:
            print(f"\n✓ df_s3['image_id'] dtype: {df_s3['image_id'].dtype}")
            print(f"✓ Sample image_id values from df_s3: {df_s3['image_id'].head(10).tolist()}")
        
        # Determine merge columns
        left_key = None
        right_key = None
        
        if 'image_id' not in df_s3.columns:
            print("ERROR: 'image_id' not in df_s3 columns")
            return None
            
        # Check df_meta for matching column
        if 'image_id' in df_meta.columns:
            left_key = 'image_id'
            right_key = 'image_id'
            print(f"✓ df_meta['image_id'] dtype: {df_meta['image_id'].dtype}")
            print(f"✓ Sample image_id values from df_meta: {df_meta['image_id'].head(10).tolist()}")
        elif 'id' in df_meta.columns:
            left_key = 'id'
            right_key = 'image_id'
            print(f"✓ df_meta['id'] dtype: {df_meta['id'].dtype}")
            print(f"✓ Sample id values from df_meta: {df_meta['id'].head(10).tolist()}")
        else:
            print("ERROR: No matching column found in df_meta")
            print("\nAvailable columns for matching:")
            print(f"df_s3 columns: {list(df_s3.columns)}")
            print(f"df_meta columns: {list(df_meta.columns)}")
            common_cols = set(df_s3.columns) & set(df_meta.columns)
            print(f"Common columns: {common_cols}")
            raise ValueError("Cannot determine merge key. Please check your CSV structure.")
        
        # Convert both merge keys to string to avoid dtype mismatch
        print("\n✓ Converting merge keys to string type...")
        df_meta[left_key] = df_meta[left_key].astype(str)
        df_s3[right_key] = df_s3[right_key].astype(str)
        
        # Perform merge
        if left_key == right_key:
            df_merged = pd.merge(df_meta, df_s3, on=left_key, how='inner')
        else:
            df_merged = pd.merge(df_meta, df_s3, left_on=left_key, right_on=right_key, how='inner')
        
        print(f"✓ Merged dataset created with {len(df_merged)} rows")
        
        # 5. Convert to CSV and upload to S3
        manifest_key = f"{self.dataset_prefix}{MANIFEST_FILE_NAME}"
        csv_buffer = BytesIO()
        df_merged.to_csv(csv_buffer, index=False)
        csv_buffer.seek(0)
        
        # Upload to S3
        self.s3_client.put_object(
            Bucket=self.bucket_name,
            Key=manifest_key,
            Body=csv_buffer.getvalue(),
            ContentType='text/csv'
        )
        
        print(f"✓ Manifest CSV saved to S3: s3://{self.bucket_name}/{manifest_key}")
        
        return df_merged




    def train_model_dataset(self, verification_result = False, test_size=0.2, random_state=42):
        """
        Split the manifest dataset into training and validation sets.
        
        Args:
            verification_result: Whether dataset verification passed
            test_size: Fraction of dataset to use for validation (default 0.2 = 20%)
            random_state: Random seed for reproducibility
        """
        manifest_file = self.create_or_read_manifest_file(verification_result)
        
        if manifest_file is None or len(manifest_file) == 0:
            print("⚠️  No manifest data to split")
            return None, None
        
        print(f"\nSplitting dataset into training and validation sets...")
        print(f"Total samples: {len(manifest_file)}")
        
        # Split the dataframe
        train_df, val_df = train_test_split(
            manifest_file, 
            test_size=test_size, 
            random_state=random_state,
            shuffle=True
        )
        
        print(f"✓ Training set: {len(train_df)} samples ({len(train_df)/len(manifest_file)*100:.1f}%)")
        print(f"✓ Validation set: {len(val_df)} samples ({len(val_df)/len(manifest_file)*100:.1f}%)")
        
        # Save
        train_df.to_csv("train_manifest.csv", index=False)
        val_df.to_csv("val_manifest.csv", index=False)

        print(f"✅ Train: {len(train_df)}  Val: {len(val_df)}")

        train_dataset = CLIPS3Dataset("train_manifest.csv")
        val_dataset   = CLIPS3Dataset("val_manifest.csv")

        train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True, num_workers=2)
        val_loader   = DataLoader(val_dataset, batch_size=16, shuffle=False, num_workers=2)
        
        print("✓ Data loaders created successfully!")

        for param in self.model.parameters():
            param.requires_grad = False

        # --- Unfreeze only projection layers and last transformer block ---
        for param in self.model.visual_projection.parameters():
            param.requires_grad = True

        for param in self.model.text_projection.parameters():
            param.requires_grad = True

        self.model.logit_scale.requires_grad = True

        # Optional: unfreeze last transformer block in each encoder
        # for param in self.model.vision_model.encoder.layers[-1].parameters():
        #     param.requires_grad = True

        # for param in self.model.text_model.encoder.layers[-1].parameters():
        #     param.requires_grad = True

        # --- Verify what’s trainable ---
        trainable = [n for n, p in self.model.named_parameters() if p.requires_grad]
        print(f"\n🟢 Trainable parameters:\n{trainable}\n")

        # --- Optimizer (only trainable params) ---
        optimizer = torch.optim.AdamW(
            (p for p in self.model.parameters() if p.requires_grad),
            lr=1e-5
        )

        # --- Training params ---
        EPOCHS = 3
        SAVE_DIR = "clip-finetuned-fashion"
        os.makedirs(SAVE_DIR, exist_ok=True)

        for epoch in range(EPOCHS):
            print(f"\n🚀 Epoch {epoch+1}/{EPOCHS}")

            # ----- TRAIN -----
            self.model.train()
            running_loss = 0.0
            for images, texts in tqdm(train_loader, desc="Training"):
                inputs = self.prcoessor(text=texts, images=images, return_tensors="pt", padding=True).to(device)

                outputs = self.model(**inputs)
                loss = outputs.loss

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

                running_loss += loss.item()

            avg_train_loss = running_loss / len(train_loader)
            print(f"🟢 Train loss: {avg_train_loss:.4f}")

            # ----- VALIDATION -----
            self.model.eval()
            val_loss = 0.0
            with torch.no_grad():
                for images, texts in tqdm(val_loader, desc="Validating"):
                    inputs = self.prcoessor(text=texts, images=images, return_tensors="pt", padding=True).to(device)
                    outputs = self.model(**inputs)
                    val_loss += outputs.loss.item()

            avg_val_loss = val_loss / len(val_loader)
            print(f"🔵 Val loss: {avg_val_loss:.4f}")

            # ----- SAVE CHECKPOINT -----
            epoch_dir = os.path.join(SAVE_DIR, f"epoch_{epoch+1}")
            os.makedirs(epoch_dir, exist_ok=True)
            self.model.save_pretrained(epoch_dir)
            self.prcoessor.save_pretrained(epoch_dir)
            print(f"💾 Saved checkpoint to {epoch_dir}")

        

# Example usage:
if __name__ == "__main__":
    # Initialize the model fine-tuning class
    fine_tuner = Model_FineTune(
        model_name="openai/clip-vit-base-patch32",
        dataset_prefix=DATASET_PREFIX,
        bucket_name=BUCKET_NAME,
        csv_path=CSV_PATH,
        images_folder=IMAGES_FOLDER,
    )
    
    # Verify the dataset exists
    verification_result = fine_tuner.verify_dataset()

    fine_tuner.train_model_dataset(verification_result)
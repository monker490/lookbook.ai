import json, boto3, os

def load_aws_session(creds_path=None):
    if creds_path is None:
        # Default to aws_creds.json in the same directory as this script
        script_dir = os.path.dirname(os.path.abspath(__file__))
        creds_path = os.path.join(script_dir, "aws_creds.json")
    
    with open(creds_path, "r") as f:
        creds = json.load(f)

    session = boto3.Session(
        aws_access_key_id=creds["accessKeyId"],
        aws_secret_access_key=creds["secretAccessKey"],
        region_name=creds.get("region", "us-east-1")
    )

    # Optionally set env vars (so s3fs or other libs see them)
    os.environ["AWS_ACCESS_KEY_ID"] = creds["accessKeyId"]
    os.environ["AWS_SECRET_ACCESS_KEY"] = creds["secretAccessKey"]
    os.environ["AWS_DEFAULT_REGION"] = creds.get("region", "us-east-1")

    return session
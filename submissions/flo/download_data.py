from google.cloud import storage
import os

def download_public_file(bucket_name, source_blob_prefix, destination_local_dir):
    storage_client = storage.Client.create_anonymous_client()
    bucket = storage_client.bucket(bucket_name)
    blobs = bucket.list_blobs(prefix=source_blob_prefix)

    if not os.path.exists(destination_local_dir):
        os.makedirs(destination_local_dir)

    for blob in blobs:
        if blob.name.endswith(".tif"):
            filename = os.path.basename(blob.name)
            blob.download_to_filename(os.path.join(destination_local_dir, filename))
            print(f"Downloaded: {filename}")

# Execution
print("Downloading S1 HandLabeled...")
download_public_file("sen1floods11", "v1.1/data/flood_events/HandLabeled/S1Hand", "./Sen1Floods11/S1")

print("Downloading Labels...")
download_public_file("sen1floods11", "v1.1/data/flood_events/HandLabeled/LabelHand", "./Sen1Floods11/Labels")
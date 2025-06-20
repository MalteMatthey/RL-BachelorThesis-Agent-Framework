import os
import hashlib
import logging
from typing import Union, Optional
from pathlib import Path
from dotenv import load_dotenv

# Load .env file from one directory above this script
dotenv_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), ".env")
load_dotenv(dotenv_path)

from b2sdk.v2 import B2Api, InMemoryAccountInfo
from b2sdk.v2.exception import FileNotPresent, NonExistentBucket

class B2Handler:
    """
    Backblaze B2 handler that connects to a bucket
    and provides methods to download and upload files.
    """
    def __init__(
        self,
        key_id: Optional[str] = None,
        app_key: Optional[str] = None,
        bucket_name: Optional[str] = None,
        quiet: bool = True
    ):
        self.logger = logging.getLogger('B2Handler')
        
        # Set logging level based on quiet mode
        if quiet:
            self.logger.setLevel(logging.ERROR)
        else:
            self.logger.setLevel(logging.INFO)
        
        # Load credentials and bucket name from parameters or environment
        self.key_id = key_id or os.getenv("B2_KEY_ID")
        self.app_key = app_key or os.getenv("B2_APPLICATION_KEY")
        self.bucket_name = bucket_name or os.getenv("B2_BUCKET_NAME")

        if not all([self.key_id, self.app_key, self.bucket_name]):
            raise ValueError(
                "Environment variables B2_KEY_ID, B2_APPLICATION_KEY, and B2_BUCKET_NAME must be set."
            )

        # Initialize B2 API and authorize account
        account_info = InMemoryAccountInfo()
        self.api = B2Api(account_info)
        self.api.authorize_account("production", self.key_id, self.app_key)

        # Retrieve the specified bucket
        try:
            self.bucket = self.api.get_bucket_by_name(self.bucket_name)
            self.logger.info(f"Connected to bucket: {self.bucket_name}")
        except NonExistentBucket:
            raise ValueError(f"Bucket '{self.bucket_name}' does not exist")
        
    def download_file(self, file_name: str, dest_path: Union[str, Path]) -> None:
        """
        Download a file from the B2 bucket and save it to a local path.
        
        Parameters:
        - file_name: the name of the file in the B2 bucket
        - dest_path: local filesystem path where the file will be saved
        """
        try:
            download_version = self.bucket.download_file_by_name(file_name)
            with open(dest_path, "wb") as local_file:
                download_version.save(local_file)
            self.logger.info(f"Successfully downloaded '{file_name}' to '{dest_path}'")
        except FileNotPresent:
            self.logger.warning(f"File not found in bucket: {file_name}")
        except Exception as e:
            self.logger.error(f"Error downloading '{file_name}': {e}")

    def upload_file(self, local_path: Union[str, Path], file_name: Optional[str] = None) -> None:
        """
        Upload a file from local filesystem to the B2 bucket.
        
        Parameters:
        - local_path: local filesystem path of the file to upload
        - file_name: name to give the file in the B2 bucket (defaults to the local filename)
        """
        local_path = Path(local_path)
        if not local_path.exists():
            self.logger.error(f"Local file does not exist: {local_path}")
            return
        
        # Use the local filename if no remote filename is specified
        remote_file_name = file_name or local_path.name
        try:
            # Use upload_bytes method which is more reliable
            with open(local_path, "rb") as local_file:
                file_contents = local_file.read()
                self.bucket.upload_bytes(
                    file_contents,
                    remote_file_name,
                    content_type=None  # Let B2 auto-detect content type
                )
            self.logger.info(f"Successfully uploaded '{local_path}' as '{remote_file_name}'")
        except Exception as e:
            self.logger.error(f"Error uploading '{local_path}': {e}")

    def upload_folder(self, local_folder: Union[str, Path], remote_folder_prefix: str = "") -> None:
        """
        Upload an entire folder to B2 bucket, maintaining folder structure.
        
        Parameters:
        - local_folder: local filesystem path of the folder to upload
        - remote_folder_prefix: prefix to add to all files in B2 (e.g., "data/" or "household_2_001/")
        """
        local_folder = Path(local_folder)
        if not local_folder.exists() or not local_folder.is_dir():
            self.logger.error(f"Local folder does not exist or is not a directory: {local_folder}")
            return
        
        self.logger.info(f"Starting folder upload: {local_folder} -> {remote_folder_prefix}")
        
        uploaded_count = 0
        try:
            # Upload all files in the folder recursively
            for file_path in local_folder.rglob("*"):
                if file_path.is_file():
                    # Create relative path for B2 (maintains folder structure)
                    relative_path = file_path.relative_to(local_folder)
                      # Construct B2 file name with folder prefix
                    b2_file_name = remote_folder_prefix + str(relative_path).replace("\\", "/")
                    
                    self.logger.debug(f"Uploading {file_path.name} -> {b2_file_name}")
                    
                    # Use upload_bytes method which is more reliable
                    with open(file_path, "rb") as local_file:
                        file_contents = local_file.read()
                        self.bucket.upload_bytes(
                            file_contents,
                            b2_file_name,
                            content_type=None  # Let B2 auto-detect content type
                        )
                    uploaded_count += 1
            
            self.logger.info(f"Successfully uploaded {uploaded_count} files from folder {local_folder}")
            
        except Exception as e:
            self.logger.error(f"Error uploading folder {local_folder}: {e}")

    def list_files(self, folder_prefix: str = "") -> list:
        """
        List files in B2 bucket with optional folder prefix.
        
        Parameters:
        - folder_prefix: prefix to filter files by (e.g., "household_2_001/")
        
        Returns:
        - List of file names in the bucket matching the prefix
        """
        try:
            file_versions = self.bucket.ls(folder_to_list=folder_prefix, recursive=True)
            file_names = [file_version.file_name for file_version, _ in file_versions]
            # print(f"[B2Handler] Found {len(file_names)} files with prefix '{folder_prefix}'")
            return file_names
        except Exception as e:
            self.logger.error(f"Error listing files with prefix '{folder_prefix}': {e}")
            return []
    
    def download_folder(self, remote_folder_prefix: str, local_folder: Union[str, Path]) -> None:
        """
        Download an entire folder from B2 bucket to local filesystem, maintaining folder structure.
        
        Parameters:
        - remote_folder_prefix: prefix of the folder in B2 (e.g., "household_2_001/")
        - local_folder: local filesystem path where the folder will be downloaded
        """
        local_folder = Path(local_folder)
        # Create local folder if it doesn't exist
        local_folder.mkdir(parents=True, exist_ok=True)
        
        self.logger.info(f"Starting folder download: {remote_folder_prefix} -> {local_folder}")
        
        try:
            # List all files with the folder prefix
            file_versions = self.bucket.ls(folder_to_list=remote_folder_prefix, recursive=True)
            file_names = [file_version.file_name for file_version, _ in file_versions]
            
            if not file_names:
                self.logger.info(f"No files found with prefix '{remote_folder_prefix}'")
                return
            
            downloaded_count = 0
            for file_name in file_names:
                # Skip if it's just a folder marker (ends with /)
                if file_name.endswith('/'):
                    continue
                
                # Create local file path maintaining folder structure
                # Remove the remote folder prefix to get relative path
                relative_path = file_name
                if file_name.startswith(remote_folder_prefix):
                    relative_path = file_name[len(remote_folder_prefix):]
                
                local_file_path = local_folder / relative_path.replace('/', os.sep)
                # Create parent directories if they don't exist
                local_file_path.parent.mkdir(parents=True, exist_ok=True)
                
                self.logger.debug(f"Downloading {file_name} -> {local_file_path}")
                
                # Download the file
                try:
                    download_version = self.bucket.download_file_by_name(file_name)
                    with open(local_file_path, "wb") as local_file:
                        download_version.save(local_file)
                    downloaded_count += 1
                except Exception as e:
                    self.logger.error(f"Error downloading '{file_name}': {e}")
            
            self.logger.info(f"Successfully downloaded {downloaded_count} files to folder {local_folder}")
            
        except Exception as e:
            self.logger.error(f"Error downloading folder '{remote_folder_prefix}': {e}")
    
    def get_file_info(self, file_name: str) -> Optional[dict]:
        """
        Get file information including content SHA1 hash from B2.
        
        Parameters:
        - file_name: the name of the file in the B2 bucket
        
        Returns:
        - Dictionary with file info (size, sha1, etc.) or None if file doesn't exist
        """
        try:
            file_versions = list(self.bucket.ls(folder_to_list="", recursive=True))
            for file_version, _ in file_versions:
                if file_version.file_name == file_name:
                    return {
                        'file_name': file_version.file_name,
                        'size': file_version.size,
                        'sha1': file_version.content_sha1,
                        'upload_timestamp': file_version.upload_timestamp
                    }
            return None
        except Exception as e:
            self.logger.error(f"Error getting file info for '{file_name}': {e}")
            return None

    def calculate_file_sha1(self, file_path: Union[str, Path]) -> str:
        """Calculate SHA1 hash of a local file."""
        sha1_hash = hashlib.sha1()
        with open(file_path, "rb") as f:
            for chunk in iter(lambda: f.read(4096), b""):
                sha1_hash.update(chunk)
        return sha1_hash.hexdigest()

    def upload_file_if_changed(self, local_path: Union[str, Path], file_name: Optional[str] = None) -> bool:
        """
        Upload a file only if its content has changed compared to the version in B2.
        
        Parameters:
        - local_path: local filesystem path of the file to upload
        - file_name: name to give the file in the B2 bucket (defaults to the local filename)
        
        Returns:
        - True if file was uploaded, False if skipped (same content)
        """
        local_path = Path(local_path)
        if not local_path.exists():
            self.logger.error(f"Local file does not exist: {local_path}")
            return False
        
        # Use the local filename if no remote filename is specified
        remote_file_name = file_name or local_path.name
        
        # Calculate local file hash
        local_sha1 = self.calculate_file_sha1(local_path)
        
        # Check if file exists in B2 and compare hashes
        remote_info = self.get_file_info(remote_file_name)
        if remote_info and remote_info['sha1'] == local_sha1:
            # File content is the same, skip upload
            return False
        try:
            # File is different or doesn't exist, overwrite it
            if remote_info:
                # File exists, delete old versions first
                self._delete_all_file_versions(remote_file_name)
            # Upload the new version
            with open(local_path, "rb") as local_file:
                file_contents = local_file.read()
                self.bucket.upload_bytes(
                    file_contents,
                    remote_file_name,
                    content_type=None  # Let B2 auto-detect content type
                )
            self.logger.info(f"Uploaded '{local_path}' as '{remote_file_name}' (content changed)")
            return True
        except Exception as e:
            self.logger.error(f"Error uploading '{local_path}': {e}")
            return False
    
    def _delete_all_file_versions(self, file_name: str) -> None:
        """Delete all versions of a file in B2"""
        try:
            # List all versions of this file
            file_versions = self.bucket.ls(folder_to_list="", recursive=True)
            for file_version, _ in file_versions:
                if file_version.file_name == file_name:
                    try:
                        self.bucket.delete_file_version(file_version.id_, file_version.file_name)
                        self.logger.info(f"Deleted version {file_version.id_} of {file_name}")
                    except Exception as e:
                        self.logger.error(f"Error deleting version {file_version.id_}: {e}")
                        
        except Exception as e:
            self.logger.error(f"Error listing file versions for {file_name}: {e}")
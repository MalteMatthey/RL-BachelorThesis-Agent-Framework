import os
import sys
import time
import logging
import threading
from pathlib import Path
from typing import Dict, Set, Optional
from watchdog.observers import Observer
from watchdog.events import FileSystemEventHandler

# Add parent directory to path to import B2Handler
sys.path.append(os.path.dirname(os.path.dirname(__file__)))
from utility.b2_handler import B2Handler

class B2SyncHandler:
    """
    B2 Synchronization service that keeps local runs folder in sync with B2 cloud storage.
    Runs on a separate thread and handles automatic upload/download of run folders.
    """
    
    def __init__(self, local_runs_folder: Optional[str] = None, sync_interval: int = 5, quiet: bool = True):
        # Setup logging (minimal verbosity)
        self.logger = logging.getLogger('B2Sync')
        if quiet:
            self.logger.setLevel(logging.ERROR)
            logging.getLogger('b2sdk').setLevel(logging.ERROR)
            logging.getLogger('urllib3').setLevel(logging.ERROR)
        else:
            self.logger.setLevel(logging.WARNING)
        # Add a NullHandler if no handlers are present (prevents duplicate logs)
        if not self.logger.hasHandlers():
            self.logger.addHandler(logging.NullHandler())
        self.quiet = quiet
        
        # Paths and configuration
        self.local_runs_folder = Path(local_runs_folder or os.path.dirname(__file__))
        self.remote_runs_prefix = "runs/"
        self.sync_interval = sync_interval
        # State tracking
        self.is_running = False
        self.sync_thread = None
        self.observer = None
        self.local_folder_states: Dict[str, float] = {}  # folder_name -> last_modified_time
        self.processing_changes = False
        self.currently_uploading: Set[str] = set()  # Track folders currently being uploaded
          # Initialize B2 handler
        try:
            self.b2_handler = B2Handler(quiet=quiet)
            if not quiet:
                self.logger.info("B2Handler initialized successfully")
        except Exception as e:
            self.logger.error(f"Failed to initialize B2Handler: {e}")
            raise
            
        # Ensure local runs folder exists
        self.local_runs_folder.mkdir(exist_ok=True)
        
    def start_sync(self, initial_only: bool = False):
        """Start the synchronization service"""
        if self.is_running:
            self.logger.warning("Sync service is already running")
            return
            
        self.is_running = True
        self.logger.info("Starting B2 synchronization service")
        
        # Initial sync - download all runs from B2
        self._initial_sync()
        
        # Start file system watcher
        if not initial_only:
            self._start_file_watcher()
        
            # Start sync thread
            self.sync_thread = threading.Thread(target=self._sync_loop, daemon=True)
            self.sync_thread.start()
        
            self.logger.info("B2 synchronization service started")
        else:
            self.logger.info("Initial sync completed, but file watcher is disabled. No further updates will be processed.")
        
    def stop_sync(self):
        """Stop the synchronization service"""
        if not self.is_running:
            return
            
        self.logger.info("Stopping B2 synchronization service")
        self.is_running = False
        
        if self.observer:
            self.observer.stop()
            self.observer.join()
            
        if self.sync_thread:
            self.sync_thread.join(timeout=10)
            
        self.logger.info("B2 synchronization service stopped")
        
    def download_results_for_run(self, run_folder_name: str) -> bool:
        """
        Download results subfolders for a specific run folder.
        
        Parameters:
        - run_folder_name: name of the run folder (e.g., "run_001_experiment")
        
        Returns:
        - True if successful, False otherwise
        """
        try:
            remote_run_path = f"{self.remote_runs_prefix}{run_folder_name}/"
            local_run_path = self.local_runs_folder / run_folder_name
            
            # List all files in the remote run folder
            file_names = self.b2_handler.list_files(remote_run_path)
            results_files = [f for f in file_names if 'results' in f.lower()]
            
            if not results_files:
                self.logger.info(f"No results files found for {run_folder_name}")
                return True
                
            # Download results files
            for file_name in results_files:
                if file_name.endswith('/'):
                    continue
                    
                relative_path = file_name[len(remote_run_path):]
                local_file_path = local_run_path / relative_path.replace('/', os.sep)
                
                # Create parent directories
                local_file_path.parent.mkdir(parents=True, exist_ok=True)
                
                self.logger.info(f"Downloading results file: {file_name}")
                self.b2_handler.download_file(file_name, local_file_path)
                
            self.logger.info(f"Successfully downloaded results for {run_folder_name}")
            return True
            
        except Exception as e:
            self.logger.error(f"Error downloading results for {run_folder_name}: {e}")
            return False
            
    def is_initial_sync_complete(self) -> bool:
        """
        Check if the initial sync from B2 is complete.
        
        Returns:
        - True if initial sync is complete, False otherwise
        """
        return hasattr(self, '_initial_sync_completed') and self._initial_sync_completed
    
    def get_sync_progress(self) -> dict:
        """
        Get current sync progress information.
        
        Returns:
        - Dictionary with sync progress details
        """
        try:
            # Get remote run count
            remote_files = self.b2_handler.list_files(self.remote_runs_prefix)
            remote_folders = set()
            for file_name in remote_files:
                if file_name.startswith(self.remote_runs_prefix) and '/' in file_name[len(self.remote_runs_prefix):]:
                    folder_name = file_name[len(self.remote_runs_prefix):].split('/')[0]
                    if folder_name.startswith('run_'):
                        remote_folders.add(folder_name)
            
            # Get local run count
            local_folders = []
            if self.local_runs_folder.exists():
                local_folders = [f for f in self.local_runs_folder.iterdir() 
                               if f.is_dir() and f.name.startswith('run_') and f.name != 'run_recipe']
            
            return {
                'remote_runs': len(remote_folders),
                'local_runs': len(local_folders),
                'is_complete': len(local_folders) >= len(remote_folders) and len(remote_folders) > 0,
                'remote_folder_names': sorted(list(remote_folders)),
                'local_folder_names': sorted([f.name for f in local_folders])
            }
            
        except Exception as e:
            self.logger.error(f"Error getting sync progress: {e}")
            return {
                'remote_runs': 0,
                'local_runs': 0,
                'is_complete': False,
                'remote_folder_names': [],
                'local_folder_names': []
            }
    
    def _initial_sync(self):
        """Download all run folders from B2 (excluding results by default)"""
        try:
            self.logger.info("Starting initial sync from B2")
            
            # Get all files in runs folder from B2
            all_files = self.b2_handler.list_files(self.remote_runs_prefix)
            
            # Extract unique run folder names
            run_folders = set()
            for file_name in all_files:
                if file_name.startswith(self.remote_runs_prefix) and '/' in file_name[len(self.remote_runs_prefix):]:
                    folder_name = file_name[len(self.remote_runs_prefix):].split('/')[0]
                    run_folders.add(folder_name)
            # Download each run folder (excluding results)
            for folder_name in run_folders:
                self._download_run_folder(folder_name, exclude_subfolders=True)
                
            self.logger.info(f"Initial sync completed. Downloaded {len(run_folders)} run folders")
            self._initial_sync_completed = True  # Mark initial sync as complete
            
        except Exception as e:
            self.logger.error(f"Error during initial sync: {e}")
            self._retry_operation(self._initial_sync)
            
    def _download_run_folder(self, folder_name: str, exclude_subfolders: bool = True):
        """Download a specific run folder from B2"""
        try:
            remote_folder_path = f"{self.remote_runs_prefix}{folder_name}/"
            local_folder_path = self.local_runs_folder / folder_name
            
            # Get all files in the remote folder
            all_files = self.b2_handler.list_files(remote_folder_path)
            
            filtered_files = []
            for f in all_files:
                rel_path = f[len(remote_folder_path):]
                # Always include feature_configs subfolder and its files
                if rel_path.startswith('feature_configs/'):
                    filtered_files.append(f)
                elif exclude_subfolders:
                    # Only include files in the root (no subfolders)
                    if '/' not in rel_path:
                        filtered_files.append(f)
                else:
                    filtered_files.append(f)
            
            # Download filtered files
            for file_name in filtered_files:
                if file_name.endswith('/'):
                    continue
                    
                relative_path = file_name[len(remote_folder_path):]
                local_file_path = local_folder_path / relative_path.replace('/', os.sep)
                
                # Create parent directories
                local_file_path.parent.mkdir(parents=True, exist_ok=True)
                
                # Download file
                self.b2_handler.download_file(file_name, local_file_path)
        except Exception as e:
            self.logger.error(f"Error downloading run folder {folder_name}: {e}")
            
    def _start_file_watcher(self):
        """Start watching the local runs folder for changes"""
        class SyncEventHandler(FileSystemEventHandler):
            def __init__(self, sync_handler):
                self.sync_handler = sync_handler
                self.last_event_time = {}
                
            def on_any_event(self, event):
                # Ignore directory events and temporary files
                if event.is_directory or event.src_path.endswith('.tmp'):
                    return
                
                # Debounce rapid file changes (ignore events within 3 seconds for better stability)
                current_time = time.time()
                if event.src_path in self.last_event_time:
                    if current_time - self.last_event_time[event.src_path] < 3.0:
                        return
                        
                self.last_event_time[event.src_path] = current_time
                if not self.sync_handler.processing_changes:
                    # Mark that we're processing changes to avoid infinite loops
                    self.sync_handler.processing_changes = True
                    try:
                        self.sync_handler._handle_file_change(event)
                    finally:
                        self.sync_handler.processing_changes = False
                        
        self.observer = Observer()
        event_handler = SyncEventHandler(self)
        self.observer.schedule(event_handler, str(self.local_runs_folder), recursive=True)
        self.observer.start()
        
    def _handle_file_change(self, event):
        """Handle file system changes"""
        # Add a small delay to allow file operations to complete
        time.sleep(0.5)
        
        # Get the run folder that was affected
        file_path = Path(event.src_path)
        try:
            run_folder_name = file_path.relative_to(self.local_runs_folder).parts[0]
            run_folder_path = self.local_runs_folder / run_folder_name
            # Skip run_recipe folder
            if run_folder_name == 'run_recipe':
                return
            
            if event.event_type == 'deleted':
                # If a file is deleted, restore the folder from B2 instead of creating a new run
                remote_files = self.b2_handler.list_files(f"{self.remote_runs_prefix}{run_folder_name}/")
                if len(remote_files) > 0:
                    self.logger.info(f"File deletion in {run_folder_name} detected, restoring from B2.")
                    self._download_run_folder(run_folder_name, exclude_subfolders=True)
                return

            if run_folder_path.exists():
                # Check if this folder already exists in B2
                remote_files = self.b2_handler.list_files(f"{self.remote_runs_prefix}{run_folder_name}/")
                if len(remote_files) > 0:
                    # Folder exists in B2 - check if we need to upload new files
                    if run_folder_name not in self.local_folder_states:
                        self.logger.info(f"Checking for new files in existing folder: {run_folder_name}")
                        self.local_folder_states[run_folder_name] = time.time()
                else:
                    # New folder that doesn't exist in B2 - schedule for proper indexing
                    if run_folder_name not in self.local_folder_states:
                        self.logger.info(f"New folder detected: {run_folder_name}, scheduling for processing")
                        self.local_folder_states[run_folder_name] = time.time()
            else:
                # Folder was deleted locally - re-download it from B2 if it exists
                remote_files = self.b2_handler.list_files(f"{self.remote_runs_prefix}{run_folder_name}/")
                if len(remote_files) > 0:
                    self.logger.info(f"Folder deleted locally, re-downloading: {run_folder_name}")
                    self._download_run_folder(run_folder_name, exclude_subfolders=True)
                
        except (ValueError, IndexError):
            # File is not in a run folder structure
            pass
            
    def _sync_loop(self):
        """Main synchronization loop"""
        while self.is_running:
            try:
                self._check_and_sync_folders()
                time.sleep(self.sync_interval)
            except Exception as e:
                self.logger.error(f"Error in sync loop: {e}")
                time.sleep(self.sync_interval)
                
    def _check_and_sync_folders(self):
        """Check for local changes and sync with B2"""
        if not self.local_runs_folder.exists():
            return
        # Get current local run folders (exclude git-tracked folders)
        local_folders = [f for f in self.local_runs_folder.iterdir() 
                        if f.is_dir() and f.name.startswith('run_') and f.name != 'run_recipe']
        
        # Get remote run folders
        remote_files = self.b2_handler.list_files(self.remote_runs_prefix)
        remote_folders = set()
        for file_name in remote_files:
            if file_name.startswith(self.remote_runs_prefix) and '/' in file_name[len(self.remote_runs_prefix):]:
                folder_name = file_name[len(self.remote_runs_prefix):].split('/')[0]
                if folder_name.startswith('run_'):
                    remote_folders.add(folder_name)
                    
        # Process each local folder
        for folder_path in local_folders:
            folder_name = folder_path.name
            
            # Check if folder needs processing
            if self._folder_needs_processing(folder_path):
                self._process_local_folder(folder_path, remote_folders)
                
        # Check for missing local folders (download them)
        local_folder_names = {f.name for f in local_folders}
        missing_folders = remote_folders - local_folder_names
        
        for missing_folder in missing_folders:
            self.logger.info(f"Downloading missing folder: {missing_folder}")
            self._download_run_folder(missing_folder, exclude_subfolders=True)
    
    def _folder_needs_processing(self, folder_path: Path) -> bool:
        """Check if a folder needs to be processed (uploaded/renamed)"""
        folder_name = folder_path.name
        
        # Skip if already being processed/uploaded
        if folder_name in self.currently_uploading:
            return False
        
        # Check if folder was recently modified
        if folder_name in self.local_folder_states:
            return True
            
        # Check if folder exists in B2 and compare with local
        remote_files = self.b2_handler.list_files(f"{self.remote_runs_prefix}{folder_name}/")
        
        if len(remote_files) == 0:
            # Folder doesn't exist in B2 at all - needs upload
            return True
              # Folder exists in B2 - check if local has different content
        try:
            # Get local files (excluding results)
            local_files = []
            for file_path in folder_path.rglob("*"):
                if file_path.is_file() and 'results' not in str(file_path).lower():
                    rel_path = file_path.relative_to(folder_path)
                    local_files.append(str(rel_path).replace(os.sep, '/'))
                    
            # Get remote files (excluding results)
            remote_file_names = []
            for file_name in remote_files:
                if 'results' not in file_name.lower() and not file_name.endswith('/'):
                    rel_path = file_name[len(f"{self.remote_runs_prefix}{folder_name}/"):]
                    remote_file_names.append(rel_path)
                    
            local_set = set(local_files)
            remote_set = set(remote_file_names)
            
            # Check if local has NEW files that need uploading
            new_local_files = local_set - remote_set
            missing_local_files = remote_set - local_set
            
            if new_local_files:
                # Local has new files - needs upload
                self.logger.info(f"Folder {folder_name} has {len(new_local_files)} new files, will upload")
                return True
            elif missing_local_files:
                # Local is missing files - download them first, don't process as "new folder"
                self.logger.info(f"Folder {folder_name} missing {len(missing_local_files)} files, re-downloading")
                self._download_run_folder(folder_name, exclude_subfolders=True)
                return False
            else:
                # Files are the same
                return False
            
        except Exception:
            # If we can't compare, assume it needs processing
            return True
        
    def _process_local_folder(self, folder_path: Path, remote_folders: Set[str]):
        """Process a local folder - handle naming conflicts and upload"""
        folder_name = folder_path.name
        
        try:
            # If folder already exists in B2, check for conflicts before uploading
            if folder_name in remote_folders:
                # Before uploading, check for conflicts to avoid overwriting remote changes.
                # A conflict exists if the remote has files that the local copy doesn't,
                # but we need to be smart about subfolders vs actual conflicts.
                remote_files_list = self.b2_handler.list_files(f"{self.remote_runs_prefix}{folder_name}/")
                remote_file_names = {f[len(f"{self.remote_runs_prefix}{folder_name}/"):] 
                                     for f in remote_files_list if not f.endswith('/') and 'results' not in f.lower()}
                
                local_files_list = []
                for file_path in folder_path.rglob("*"):
                    if file_path.is_file() and 'results' not in str(file_path).lower():
                        rel_path = file_path.relative_to(folder_path)
                        local_files_list.append(str(rel_path).replace(os.sep, '/'))
                local_file_names = set(local_files_list)
                # Check for true conflicts vs missing subfolders
                missing_remote_files = remote_file_names - local_file_names
                new_local_files = local_file_names - remote_file_names
                
                if missing_remote_files:
                    # Remote has files we don't have - check if they're in different subfolders
                    # Get files in root directory (not in subfolders)
                    missing_root_files = {f for f in missing_remote_files if '/' not in f}
                    
                    if missing_root_files:
                        # Remote has root-level files we don't have - this is a real conflict
                        self.logger.warning(
                            f"Conflict detected for '{folder_name}'. Remote has root files not present locally: {missing_root_files}. "
                            "Syncing from remote to get the latest version."
                        )
                        self._download_run_folder(folder_name, exclude_subfolders=True)
                    else:
                        # Only subfolder differences - safe to upload local changes (no automatic download of remote subfolders)
                        if new_local_files:
                            self.logger.info(f"Folder '{folder_name}' has new local files/subfolders, uploading changes.")
                            self._upload_folder_to_b2(folder_path)
                        else:
                            self.logger.info(f"Folder '{folder_name}' has no new local changes to upload.")
                else:
                    # No missing remote files, proceed with uploading local changes
                    if new_local_files:
                        self.logger.info(f"Folder '{folder_name}' exists in B2, uploading new local files.")
                        self._upload_folder_to_b2(folder_path)
                    else:
                        self.logger.info(f"Folder '{folder_name}' is already in sync with B2.")
                
                # Remove from processing queue
                if folder_name in self.local_folder_states:
                    del self.local_folder_states[folder_name]
                return

            # --- Logic for NEW folders that are not in B2 ---
            # Parse run number and suffix
            parts = folder_name.split('_', 2)
            if len(parts) < 2 or parts[0] != 'run':
                self.logger.warning(f"Invalid run folder name format: {folder_name}")
                return
            # Check if the second part is a valid number
            try:
                run_number = int(parts[1])
            except ValueError:
                self.logger.warning(f"Invalid run number in folder name: {folder_name}")
                return
                
            suffix = parts[2] if len(parts) > 2 else ""
            # Get all existing run numbers and also include local folders being processed
            existing_numbers = []
            
            # Add numbers from remote folders
            for remote_folder in remote_folders:
                try:
                    remote_parts = remote_folder.split('_', 2)
                    if len(remote_parts) >= 2 and remote_parts[0] == 'run':
                        existing_numbers.append(int(remote_parts[1]))
                except ValueError:
                    continue
            
            # Add numbers from local folders (to avoid conflicts during batch processing)
            local_folders = [f for f in self.local_runs_folder.iterdir() 
                           if f.is_dir() and f.name.startswith('run_') and f != folder_path]
            for local_folder in local_folders:
                try:
                    local_parts = local_folder.name.split('_', 2)
                    if len(local_parts) >= 2 and local_parts[0] == 'run':
                        local_number = int(local_parts[1])
                        if local_number not in existing_numbers:
                            existing_numbers.append(local_number)
                except ValueError:
                    continue
                    
            # Find the next available run number (always sequential from 1)
            next_number = 1
            while next_number in existing_numbers:
                next_number += 1
            
            # Determine correct folder name - enforce sequential indexing
            correct_name = folder_name
            
            # Folder doesn't exist in remote, apply naming logic
            if run_number <= len(existing_numbers) + 1 and run_number not in existing_numbers:
                # Use the requested number if it's reasonable and available
                correct_name = folder_name
            else:
                # Use next available sequential number for high indices or conflicts
                correct_name = f"run_{next_number:03d}" + (f"_{suffix}" if suffix else "")
                    
            # Rename folder if needed
            if correct_name != folder_name:
                new_path = folder_path.parent / correct_name
                if new_path.exists():
                    # Target exists, use next available number
                    correct_name = f"run_{next_number:03d}" + (f"_{suffix}" if suffix else "")
                    new_path = folder_path.parent / correct_name
                    
                self.logger.info(f"Renaming folder: {folder_name} -> {correct_name}")
                folder_path.rename(new_path)
                folder_path = new_path
                
            # Upload folder to B2
            self._upload_folder_to_b2(folder_path)
            
            # Remove from processing queue
            if folder_name in self.local_folder_states:
                del self.local_folder_states[folder_name]
            if correct_name in self.local_folder_states:
                del self.local_folder_states[correct_name]
                
        except Exception as e:
            self.logger.error(f"Error processing folder {folder_name}: {e}")
            
    def _folders_content_different(self, local_folder: Path, remote_folder_name: str) -> bool:
        """Compare local folder with remote folder contents"""
        try:
            # Get local files
            local_files = []
            for file_path in local_folder.rglob("*"):
                if file_path.is_file() and 'results' not in str(file_path).lower():
                    rel_path = file_path.relative_to(local_folder)
                    local_files.append(str(rel_path).replace(os.sep, '/'))
                    
            # Get remote files
            remote_files = self.b2_handler.list_files(f"{self.remote_runs_prefix}{remote_folder_name}/")
            remote_file_names = []
            
            for file_name in remote_files:
                if 'results' not in file_name.lower() and not file_name.endswith('/'):
                    rel_path = file_name[len(f"{self.remote_runs_prefix}{remote_folder_name}/"):]
                    remote_file_names.append(rel_path)
            # Compare file lists
            return set(local_files) != set(remote_file_names)
            
        except Exception as e:
            self.logger.error(f"Error comparing folder contents: {e}")
            return True  # Assume different if we can't compare
            
    def _upload_folder_to_b2(self, folder_path: Path):
        """Upload only new/changed files in a folder to B2"""
        try:
            folder_name = folder_path.name
            remote_prefix = f"{self.remote_runs_prefix}{folder_name}/"
            
            # Mark folder as being uploaded to prevent duplicate processing
            self.currently_uploading.add(folder_name)
            
            uploaded_count = 0
            skipped_count = 0
            
            for file_path in folder_path.rglob("*"):
                if file_path.is_file():
                    relative_path = file_path.relative_to(folder_path)
                    rel_path_str = str(relative_path).replace(os.sep, "/")
                    remote_file_name = remote_prefix + rel_path_str
                    
                    # Use content-based upload - only upload if file content changed
                    if self.b2_handler.upload_file_if_changed(file_path, remote_file_name):
                        uploaded_count += 1
                    else:
                        skipped_count += 1
                    
            if uploaded_count > 0:
                self.logger.info(f"Uploaded {uploaded_count} new/changed files for {folder_name}")
            if skipped_count > 0:
                self.logger.info(f"Skipped {skipped_count} unchanged files for {folder_name}")
                
        except Exception as e:
            self.logger.error(f"Error uploading folder {folder_path.name}: {e}")
            self._retry_operation(lambda: self._upload_folder_to_b2(folder_path))
        finally:
            # Remove from upload tracking
            self.currently_uploading.discard(folder_name)
            
    def _retry_operation(self, operation, max_retries: int = 3, delay: int = 5):
        """Retry an operation with exponential backoff"""
        for attempt in range(max_retries):
            try:
                operation()
                return
            except Exception as e:
                if attempt < max_retries - 1:
                    wait_time = delay * (2 ** attempt)
                    self.logger.warning(f"Operation failed (attempt {attempt + 1}/{max_retries}), "
                                      f"retrying in {wait_time} seconds: {e}")
                    time.sleep(wait_time)
                else:
                    self.logger.error(f"Operation failed after {max_retries} attempts: {e}")
                    
# Example usage
if __name__ == "__main__":
    # Create sync handler
    sync_handler = B2SyncHandler()
    
    try:
        # Start synchronization
        sync_handler.start_sync()
        
        # Keep running
        while True:
            time.sleep(1)
            
    except KeyboardInterrupt:
        logging.getLogger('B2Sync').info("\nShutting down...")
        sync_handler.stop_sync()
#!/usr/bin/env python3
"""
B2 Synchronization Command Line Tool
- Run continuous sync
- Download results for specific run folders
"""
import os
import sys
import argparse
from pathlib import Path

# Add parent directory to path to import B2Handler
sys.path.append(os.path.dirname(os.path.dirname(__file__)))

from runs.b2_sync import B2SyncHandler

def list_run_folders():
    """List available run folders"""
    runs_dir = Path(__file__).parent
    folders = [f.name for f in runs_dir.iterdir() 
              if f.is_dir() and f.name.startswith('run_') and f.name != 'run_recipe']
    return sorted(folders)

def download_results(folder_name):
    """Download results for a specific run folder"""
    print(f"📥 Downloading results for: {folder_name}")
    
    try:
        sync_handler = B2SyncHandler()
        success = sync_handler.download_results_for_run(folder_name)
        
        if success:
            print(f"✅ Downloaded results for {folder_name}")
            
            # Show what was downloaded
            runs_dir = Path(__file__).parent
            folder_path = runs_dir / folder_name
            if folder_path.exists():
                results_files = list(folder_path.rglob("*"))
                results_files = [f for f in results_files if 'results' in str(f).lower()]
                if results_files:
                    print(f"📁 {len(results_files)} results files downloaded")
        else:
            print(f"❌ Failed to download results for {folder_name}")
            
    except Exception as e:
        print(f"❌ Error: {e}")

def run_continuous_sync():
    """Run continuous B2 synchronization"""
    print("B2 Sync Service - Starting...")
    
    # Initialize sync handler
    try:
        sync_handler = B2SyncHandler()
        print("✓ Connected to B2")
    except Exception as e:
        print(f"✗ Failed to connect: {e}")
        return 1
      # Start synchronization service
    try:
        print("🔄 Starting sync service...")
        sync_handler.start_sync()
        print("💬 Type commands (help, list, download <folder>, quit):")
        
        # Interactive command loop
        while True:
            try:
                command = input("sync> ").strip().lower()
                
                if command in ['quit', 'exit', 'q']:
                    break
                elif command == 'help':
                    print("Available commands:")
                    print("  help                    - Show this help")
                    print("  list                    - List available run folders")
                    print("  download <folder_name>  - Download results for a folder")
                    print("  quit                    - Stop the service")
                elif command == 'list':
                    folders = list_run_folders()
                    if folders:
                        print(f"📁 {len(folders)} run folders:")
                        for folder in folders:
                            print(f"   • {folder}")
                    else:
                        print("📁 No run folders found")
                elif command.startswith('download '):
                    folder_name = command[9:].strip()
                    if folder_name:
                        download_results(folder_name)
                    else:
                        print("❌ Please specify a folder name: download <folder_name>")
                elif command == '':
                    continue  # Empty input, just continue
                else:
                    print(f"❓ Unknown command: {command}")
                    print("Type 'help' for available commands")
                    
            except EOFError:
                # Ctrl+D pressed
                break
            except KeyboardInterrupt:
                # Ctrl+C pressed
                break
                
    except KeyboardInterrupt:
        print("\n\n⏹️  Shutdown requested...")
        
    except Exception as e:
        print(f"\n❌ Error during synchronization: {e}")
        
    finally:
        # Stop the synchronization service
        try:
            print("Stopping synchronization service...")
            sync_handler.stop_sync()
            print("✓ Synchronization service stopped")
        except Exception as e:
            print(f"⚠️  Error stopping service: {e}")
    
    print("\n" + "=" * 60)
    print("SYNCHRONIZATION SERVICE ENDED")
    print("=" * 60)
    return 0

def main():
    """Main entry point"""
    parser = argparse.ArgumentParser(description='B2 Synchronization Tool')
    subparsers = parser.add_subparsers(dest='command', help='Available commands')
      # Sync command
    subparsers.add_parser('sync', help='Run continuous synchronization')
    
    # Download command
    download_parser = subparsers.add_parser('download', help='Download results for a run folder')
    download_parser.add_argument('folder_name', help='Name of the run folder')
    
    # List command
    subparsers.add_parser('list', help='List available run folders')
    
    args = parser.parse_args()
    
    if args.command == 'sync':
        return run_continuous_sync()
    elif args.command == 'download':
        download_results(args.folder_name)
        return 0
    elif args.command == 'list':
        folders = list_run_folders()
        if folders:
            print(f"📁 Available run folders ({len(folders)}):")
            for folder in folders:
                print(f"   • {folder}")
        else:
            print("📁 No run folders found")
        return 0
    else:
        parser.print_help()
        return 1

if __name__ == "__main__":
    sys.exit(main())

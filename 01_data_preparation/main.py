#!/usr/bin/env python3
"""
Main script for processing household data from API to Parquet files.
"""

import os
from dotenv import load_dotenv
from api_client import HouseholdAPIClient
from data_processor import DataProcessor

# Configuration
HOUSEHOLD_ID = 2
START_TIME = "2023-01-01T00:00:00Z"
END_TIME = "2023-12-31T22:00:00Z"


def main():
    """Main execution function."""
    print("Household Data Processing Script")
    print("=" * 50)
    
    # Load environment variables
    load_dotenv()
    api_key = os.getenv('HOUSEHOLD_API_KEY')
    
    if not api_key:
        raise ValueError("HOUSEHOLD_API_KEY not found in .env file")
    
    print(f"Processing household {HOUSEHOLD_ID}")
    print(f"Time range: {START_TIME} to {END_TIME}")
    print()
    
    # Initialize API client and data processor
    api_client = HouseholdAPIClient(api_key, verbose=True)
    processor = DataProcessor(api_client, verbose=True)
    
    # Process the data
    try:
        output_folder = processor.process_household_data(
            HOUSEHOLD_ID, 
            START_TIME, 
            END_TIME
        )
        
        print("\n" + "=" * 50)
        print("Processing completed successfully!")
        print(f"Output folder: {output_folder}")
        
    except KeyboardInterrupt:
        print("\n\nProcessing interrupted by user.")
    except Exception as e:
        print(f"\nError during processing: {e}")
        raise


if __name__ == "__main__":
    main()
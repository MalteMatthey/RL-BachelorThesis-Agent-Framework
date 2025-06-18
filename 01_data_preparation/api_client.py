"""
API Client for Household Data API
"""

import requests
import time
from typing import Dict, List, Optional


class HouseholdAPIClient:
    """Client for interacting with the Household Data API."""
    
    def __init__(self, api_key: str, verbose: bool = True):
        """
        Initialize the API client.
        
        Args:
            api_key: API key for authentication
            verbose: Whether to print progress messages
        """
        self.api_key = api_key
        self.verbose = verbose
        self.base_url = "https://api.matthey.one"
        self.session = requests.Session()
        self.session.headers.update({'x-api-key': self.api_key})
    
    def _log(self, message: str):
        """Log a message if verbose mode is enabled."""
        if self.verbose:
            print(f"[API] {message}")
    
    def _make_request_with_retry(self, url: str, params: Optional[Dict] = None) -> Dict:
        """
        Make a GET request with retry on timeouts and server errors, but not on 404.
        
        Args:
            url: URL to request
            params: Query parameters
            
        Returns:
            JSON response data
            
        Raises:
            requests.HTTPError: For 404 and other client errors that shouldn't be retried
        """
        while True:
            try:
                self._log(f"Making request to: {url}")
                if params:
                    self._log(f"Parameters: {params}")
                
                response = self.session.get(url, params=params, timeout=300)
                
                # Don't retry on 404 and other client errors (4xx), but DO retry server errors (5xx)
                if response.status_code == 404:
                    self._log(f"Resource not found (404): {url}")
                    response.raise_for_status()
                elif 400 <= response.status_code < 500:
                    self._log(f"Client error ({response.status_code}): {response.text}")
                    response.raise_for_status()
                
                # Check for success
                response.raise_for_status()
                
                data = response.json()
                self._log("Request successful")
                return data
                
            except requests.exceptions.HTTPError as e:
                # Only retry server errors (5xx) and timeouts, not client errors (4xx)
                if hasattr(e.response, 'status_code') and 500 <= e.response.status_code < 600:
                    self._log(f"Server error ({e.response.status_code}) - will retry: {e}")
                    self._log("Retrying in 10 seconds...")
                    time.sleep(10)
                else:
                    # Don't retry client errors (4xx) - they're final
                    raise e
            except Exception as e:
                self._log(f"Request failed (will retry): {e}")
                self._log("Retrying in 5 seconds...")
                time.sleep(5)
    
    def get_household_metadata(self, household_id: int) -> Dict:
        """
        Get household metadata.
        
        Args:
            household_id: ID of the household
            
        Returns:
            Household metadata dictionary
        """
        url = f"{self.base_url}/metadata/households/{household_id}"
        return self._make_request_with_retry(url)
    
    def get_location_metadata(self, location_id: int) -> Dict:
        """
        Get location metadata.
        
        Args:
            location_id: ID of the location
            
        Returns:
            Location metadata dictionary
        """
        url = f"{self.base_url}/metadata/locations/{location_id}"
        return self._make_request_with_retry(url)
    
    def get_rl_agent_state(self, household_id: int, start_time: str, end_time: str) -> List[Dict]:
        """
        Get RL agent state data for a time period.
        
        Args:
            household_id: ID of the household
            start_time: Start time in UTC format (e.g., '2020-01-01T00:00:00Z')
            end_time: End time in UTC format
            
        Returns:
            List of state data records
        """
        url = f"{self.base_url}/rl_agent_state/"
        params = {
            'household_id': household_id,
            'start_time': start_time,
            'end_time': end_time,
            'resolution_minutes': 15
        }
        
        return self._make_request_with_retry(url, params)

"""
Experiment tracking module for managing Weights & Biases integration.
Handles experiment initialization, metric logging, and artifact management.
"""
import wandb
from typing import Dict, List, Optional


class ExperimentTracker:
    """Manages experiment tracking with Weights & Biases."""
    
    def __init__(
        self, 
        use_wandb: bool, 
        project_name: str, 
        config: dict, 
        group: Optional[str] = None,
        job_type: Optional[str] = None,
        run_name: Optional[str] = None,
        tags: Optional[List[str]] = None, 
        notes: Optional[str] = None,
        resume_run_id: Optional[str] = None
    ):
        self.use_wandb = use_wandb
        self.run = None
        self._is_finished = False
        if not self.use_wandb:
            return        
            
        # Extract algorithm name - handle both original and flattened config
        algorithm_name = 'unknown'
        if 'algorithm' in config:
            if isinstance(config['algorithm'], dict):
                algorithm_name = config['algorithm']['name']
            else:
                algorithm_name = str(config['algorithm'])
        
        # Resume existing run or create new one
        if resume_run_id:
            print(f"🔄 Resuming W&B run: {resume_run_id}")
            self.run = wandb.init(
                project=project_name,
                id=resume_run_id,
                resume="must",
                config=config
            )
        else:
            final_run_name = run_name or f"{config.get('run_name', 'default')}_{algorithm_name}"
            self.run = wandb.init(
                project=project_name,
                config=config,
                group=group,
                job_type=job_type,
                name=final_run_name,
                tags=tags or ["reinforcement-learning", "battery-control", "household-energy"],
                notes=notes or f"Training {algorithm_name} agent for household battery control"
            )

    def log_artifact(self, model_path: str, name: str, description: str):
        """Log a model artifact to W&B."""
        if not self.use_wandb or not self.run:
            return
        
        artifact = wandb.Artifact(name=name, type="model", description=description)
        artifact.add_file(model_path)
        self.run.log_artifact(artifact)
        
    def log_metrics(self, metrics: Dict, step: Optional[int] = None):
        """Log metrics to W&B without committing (for batched logging)."""
        if not self.use_wandb or not self.run:
            return
        
        # Use log without commit for general experiment metrics
        wandb.log(metrics, step=step, commit=False)

    def finish(self, exit_code: int = 0):
        """Finish the W&B run."""
        if self.use_wandb and self.run and not self._is_finished:
            # Commit any pending logs before finishing
            wandb.log({}, commit=True)
            self.run.finish(exit_code=exit_code)
            self._is_finished = True

    @property
    def url(self) -> Optional[str]:
        """Get the W&B run URL."""
        return self.run.url if self.use_wandb and self.run else None
    
    @property
    def id(self) -> Optional[str]:
        """Get the W&B run ID."""
        return self.run.id if self.use_wandb and self.run else None
    
    @property
    def is_finished(self) -> bool:
        """Check if the W&B run has finished."""
        if not self.use_wandb or not self.run:
            return True
        return self._is_finished

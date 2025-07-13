import sys
from pathlib import Path

# Add src to sys.path for data and other imports
sys.path.append(str(Path(__file__).parent.parent / "03_model_run" / "src"))

# Add 03_model_run to sys.path for compatibility with non-standard package name
sys.path.append(str(Path(__file__).parent.parent / "03_model_run"))

# --- Import from our new modular files ---
from agents import RuleBasedAgent
from evaluation_runner import run_evaluation_episode
from reporting import generate_summary_report, generate_comparison_plots

# --- Import from your existing project src ---
from src.training.factories import create_environment, create_model # type: ignore
from src.data.data_source import DataSource # type: ignore
from src.config.loaders import load_household_config, load_model_params # type: ignore

# Configure logging
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def main(run_folder: str, model_filename: str):
    """
    Main function to orchestrate the model evaluation pipeline.
    """
    run_path = Path(run_folder)
    model_path = run_path / model_filename
    analysis_dir = run_path / "test_analysis"
    analysis_dir.mkdir(exist_ok=True)
    
    logger.info("=== Starting Final Model Evaluation ===")
    logger.info(f"Model: {model_path}")
    logger.info(f"Analysis will be saved to: {analysis_dir}")

    # 1. Load Configs and Test Data
    logger.info("1. Loading configurations and data...")
    household_config = load_household_config(run_path / "household_config.json")
    model_params = load_model_params(run_path / "model_params.json")
    test_features_file = run_path / "processed_features_test.parquet"
    test_data_source = DataSource(test_features_file)

    # 2. Create Evaluation Environment
    logger.info("2. Creating evaluation environment...")
    eval_env_params = model_params['environment'].copy()
    eval_env_params['episode_management'] = {'mode': 'sequential'}
    eval_env_params['is_evaluation_env'] = True
    env = create_environment(test_data_source, household_config, eval_env_params, n_envs=1, log_dir=analysis_dir)
    
    # Extract unwrapped env for agent initialization
    unwrapped_env = env.envs[0].env
    is_recurrent = "Lstm" in model_params.get("sb3_params", {}).get("policy", "")

    logger.info("Ensuring 'charge_surplus' and 'discharge_to_load' actions are available...")
    for smart_action in ['charge_surplus', 'discharge_to_load']:
        if smart_action not in unwrapped_env.actions:
            unwrapped_env.actions.append(smart_action)

    # 3. Load RL Agent
    logger.info("3. Loading trained RL agent...")
    rl_agent = create_model(env, model_params, checkpoint_path=model_path)
    
    # 4. Initialize Rule-Based Agent with Fair Information Constraints
    logger.info("4. Initializing rule-based agent with fair information constraints...")
    unwrapped_env = env.envs[0].env
    
    # Rule-Based Agent will use non-standardized lagged data directly from DataSource
    # This ensures it gets actual kWh values, not standardized features
    rule_based_agent = RuleBasedAgent(
        battery=unwrapped_env.battery,
        data_source=test_data_source
    )

    # 5. Run Evaluations
    logger.info("5. Running evaluation episodes...")
    action_type = model_params['environment']['action_space']['type']
    
    # Run for RL Agent
    rl_results_df = run_evaluation_episode(
        agent=rl_agent, env=env, data_source=test_data_source, 
        agent_type="RL Agent", is_recurrent=is_recurrent,
        use_continuous=(action_type == 'continuous'),
        action_meanings=unwrapped_env.get_action_meanings()
    )
    
    # Run for Rule-Based Agent
    rule_results_df = run_evaluation_episode(
        agent=rule_based_agent, env=env, data_source=test_data_source,
        agent_type="Rule-Based Agent", is_recurrent=is_recurrent,
        use_continuous=(action_type == 'continuous'),
        action_meanings=unwrapped_env.get_action_meanings()
    )

    # Save detailed results
    rl_results_df.to_csv(analysis_dir / "rl_agent_results.csv", index=False)
    rule_results_df.to_csv(analysis_dir / "rule_based_agent_results.csv", index=False)
    logger.info("Detailed results saved to CSV.")

    # 6. Generate Summary Report and Plots
    logger.info("6. Generating final report and plots...")
    generate_summary_report(rl_results_df, rule_results_df, analysis_dir)
    generate_comparison_plots(
        rl_results_df, 
        rule_results_df, 
        action_type,
        analysis_dir, 
        action_meanings=unwrapped_env.get_action_meanings()
    )

    # 7. Cleanup
    env.close()
    logger.info("=== Evaluation Complete ===")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Evaluate a trained RL model against a rule-based baseline.")
    parser.add_argument("--run-folder", type=str, required=True, help="Path to the run folder.")
    parser.add_argument("--model-filename", type=str, default="best_model.zip", help="Filename of the trained model.")
    args = parser.parse_args()
    
    main(args.run_folder, args.model_filename)
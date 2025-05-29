import json
import pickle
from pathlib import Path
from pprint import pp
from typing import Annotated

import gymnasium as gym
from job_shop_lib.dispatching import Dispatcher
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import typer
from job_shop_lib import Schedule
from loguru import logger
from sb3_contrib import MaskablePPO
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures
from stable_baselines3.common.env_util import make_vec_env

from robust_jssp.collect_robustness_scores import collect_scores
from robust_jssp.generate_data import JssEnv
from robust_jssp.robust_model import RobustJssEnv
from robust_jssp.simulation import process_parallel, robustness_measure, simulate

BASE_PATH = Path(__file__).parent.parent.parent

app = typer.Typer()


def run_normal_jssp(instance: str, explore: bool):
    gym.register("master_thesis/JssEnv-v1", entry_point=JssEnv)  # type: ignore[wrong-arg]
    policy_kwargs = dict(net_arch=[319, 319])
    new_model = MaskablePPO(
        "MlpPolicy",
        make_vec_env(
            "master_thesis/JssEnv-v1",
            env_kwargs=dict(
                instance_name=instance, base_path=BASE_PATH, random=explore
            ),
            n_envs=8,
        ),
        verbose=1,
        policy_kwargs=policy_kwargs,
        gamma=1.0,
        learning_rate=5e-4,
        n_epochs=12,
        clip_range=0.541,
        clip_range_vf=0.541,
    )
    new_model.learn(total_timesteps=100_000)
    if not explore:
        new_model.save(BASE_PATH / f"models/{instance}_model")
        new_model = MaskablePPO.load(
            BASE_PATH / f"models/{instance}_model",
            env=make_vec_env(
                "master_thesis/JssEnv-v1",
                env_kwargs=dict(instance_name=instance, base_path=BASE_PATH),
                n_envs=8,
            ),
        )
        env = gym.make("master_thesis/JssEnv-v1", instance_name=instance)
        obs, _ = env.reset()
        done = False
        while not done:
            action, _ = new_model.predict(
                obs, deterministic=True, action_masks=env.unwrapped.action_masks()
            )
            obs, reward, done, _, _ = env.step(action)
        env.unwrapped.render("human")
        env.unwrapped.dispatcher.schedule.metadata["makespan"] = env.unwrapped.dispatcher.schedule.makespan()
        with open(BASE_PATH / f"schedule_{instance}.json", "w") as f:
            json.dump(env.unwrapped.dispatcher.schedule.to_dict(), f)
        plt.savefig(BASE_PATH / f"figures/{instance}_schedule.png")
        plt.close()


def run_simulation(
    instance: str,
    rho_lower: float,
    rho_upper: float,
    cut_off: float,
    alpha: float = 0.95,
    limit: int = 750,
    n_simulations: int = 500,
):
    process_parallel(
        instance,
        base_path=BASE_PATH,
        rho_lower=rho_lower,
        rho_upper=rho_upper,
        alpha=alpha,
        limit=limit,
        n_simulations=n_simulations,
        cut_off=cut_off,
    )


def run_collect_scores(
    instance: str,
    use_all: bool = False,
):
    """Collect the robustness scores for the given instance."""
    save_path = BASE_PATH / "robustness_scores" / f"{instance}_robustness_scores.csv"
    if use_all:
        schedule_paths = BASE_PATH / "saved_schedules"
        df = pd.DataFrame()
        for path in schedule_paths.iterdir():
            if path.is_dir():
                collected_df = collect_scores(
                    path.name,
                    save_data_path=save_path,
                    limit=1_000_000,
                )
                if len(df) == 0:
                    df = pd.concat([df, collected_df], ignore_index=True)
        df.to_csv(save_path, index=False)
    else:
        collect_scores(instance, save_data_path=save_path)


def run_linear_regression(
    instance: str,
):
    save_path = BASE_PATH / "robustness_scores" / f"{instance}_robustness_scores.csv"
    df = pd.read_csv(save_path)
    X = df.drop(columns=["robustness_score"])
    # y = 1.0 / np.maximum(df["robustness_score"], 1e-6)  # Avoid division by zero
    y = df["robustness_score"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=23890
    )

    model = Pipeline(
        steps=[("pf", PolynomialFeatures(degree=4)), ("lr", LinearRegression())]
    )

    mask = y_train <= 10.0
    mask &= y_train >= 0.0

    logger.info("Ignoring {} samples", len(y_train) - np.sum(mask))

    y_train = y_train[mask]
    X_train = X_train[mask]

    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    # mask = 1 / y_pred <= 10.0
    # mask &= 1 / y_pred >= 0.0
    # plt.scatter(y_test, y_pred)
    # plt.xlabel("True Robustness Score")
    # plt.ylabel("Predicted Robustness Score")
    # plt.title("True vs Predicted Robustness Score")
    # # Add a diagonal line
    # plt.plot([0, 2], [0, 2], "r--")
    # plt.show()
    mse = mean_squared_error(y_test, y_pred)
    logger.info(f"Mean Squared Error: {mse}")
    # print(np.round(model.named_steps["lr"].coef_, 1))

    # Save the model
    with open(BASE_PATH / f"models/lr_model_{instance}.pkl", "wb") as f:
        pickle.dump(model, f)
    return


def run_robust_jssp(instance: str, robust_timesteps: int = 300_000):
    gym.register("master_thesis/JssEnvRobust-v1", entry_point=RobustJssEnv)
    policy_kwargs = dict(net_arch=[319, 319])
    new_model = MaskablePPO(
        "MlpPolicy",
        make_vec_env(
            "master_thesis/JssEnvRobust-v1",
            env_kwargs=dict(instance_name=instance, base_path=BASE_PATH),
            n_envs=8,
        ),
        verbose=1,
        policy_kwargs=policy_kwargs,
        gamma=1.0,
        learning_rate=2e-5,
        n_epochs=12,
        clip_range=0.541,
        clip_range_vf=0.541,
        tensorboard_log=f"logs/robust_jssp_logs_{instance}",
    )
    new_model.learn(total_timesteps=robust_timesteps)
    new_model.save(BASE_PATH / f"models/{instance}_robust_model")
    new_model = MaskablePPO.load(
        BASE_PATH / f"models/{instance}_robust_model",
        env=make_vec_env(
            "master_thesis/JssEnvRobust-v1",
            env_kwargs=dict(instance_name=instance, base_path=BASE_PATH),
            n_envs=8,
        ),
    )
    env = gym.make("master_thesis/JssEnvRobust-v1", instance_name=instance)
    obs, _ = env.reset()
    done = False
    while not done:
        action, _ = new_model.predict(
            obs, deterministic=True, action_masks=env.unwrapped.action_masks()
        )
        obs, reward, done, _, _ = env.step(action)
    env.unwrapped.render("human")
    dispatcher: Dispatcher = env.unwrapped.dispatcher
    print(dispatcher.schedule.makespan())

    dispatcher.schedule.metadata["start_times"] = {
        op.operation.operation_id: op.start_time
        for op in dispatcher.scheduled_operations()
    }
    dispatcher.schedule.metadata["makespan"] = dispatcher.schedule.makespan()
    with open(BASE_PATH / f"robust_schedule_{instance}.json", "w") as f:
        json.dump(env.unwrapped.dispatcher.schedule.to_dict(), f)
    plt.savefig(BASE_PATH / f"figures/{instance}_robust_schedule.png")
    plt.close()


def get_robustness_score(
    instance: str,
    robust_schedule: bool,
    rho_lower: float,
    rho_upper: float,
    cut_off: float = 0.1,
) -> tuple[float, float, float, float]:
    """Retrieve the robustness score for the given instance.

    The robust schedule is used if robust_schedule is True, otherwise the
    normal schedule is used.
    """
    if robust_schedule:
        with open(BASE_PATH / f"robust_schedule_{instance}.json", "r") as f:
            schedule_dict = json.load(f)
    else:
        with open(BASE_PATH / f"schedule_{instance}.json", "r") as f:
            schedule_dict = json.load(f)
    schedule = Schedule.from_dict(**schedule_dict)
    lower_duration = schedule.instance.durations_matrix_array * rho_lower
    upper_duration = schedule.instance.durations_matrix_array * rho_upper
    makespans, initial_makespan = simulate(
        schedule,
        lower_duration,
        upper_duration,
        n_simulations=100_000,
        cut_off=cut_off,
    )
    robustness_score = robustness_measure(makespans, initial_makespan)
    logger.info(f"{instance} robustness score: {robustness_score}")
    return robustness_score, initial_makespan, np.mean(makespans), np.std(makespans)


def make_paths():
    (BASE_PATH / "models").mkdir(parents=True, exist_ok=True)
    (BASE_PATH / "figures").mkdir(parents=True, exist_ok=True)
    (BASE_PATH / "robustness_scores").mkdir(parents=True, exist_ok=True)
    (BASE_PATH / "saved_schedules").mkdir(parents=True, exist_ok=True)
    return


@app.command()
def main(
    instances: Annotated[
        list[str],
        typer.Option(
            help=(
                "The instances that will be used to train the model, a repeat "
                "the option call for each instance."
            )
        ),
    ] = ["ft06", "ft10", "la01", "la10", "la20"],
    rho_lower: float = -0.1,
    rho_upper: float = 0.4,
    alpha: float = 0.95,
    limit: int = 750,
    n_simulations: int = 500,
    skip_collection: bool = False,
    cut_off: float = 0.1,
    use_all: bool = True,
    robust_timesteps: int = 300_000,
):
    logger.add("logs/run.log", level="DEBUG", rotation="1 MB")
    logger.debug(f"Running {instances}")
    scores = {}
    for instance in instances:
        if skip_collection:
            logger.info(f"Skipping collection for {instance}")
            continue
        make_paths()
        run_normal_jssp(instance, explore=False)
        normal_score, makespan, mean_makespan, standard_deviation = (
            get_robustness_score(
                instance,
                robust_schedule=False,
                rho_lower=rho_lower,
                rho_upper=rho_upper,
            )
        )
        scores[f"{instance}_normal_score"] = normal_score
        scores[f"{instance}_normal_makespan"] = makespan
        scores[f"{instance}_mean_makespan"] = mean_makespan
        scores[f"{instance}_std_makespan"] = standard_deviation
        run_normal_jssp(instance, explore=True)
        run_simulation(
            instance,
            rho_lower=rho_lower,
            rho_upper=rho_upper,
            alpha=alpha,
            limit=limit,
            n_simulations=n_simulations,
            cut_off=cut_off,
        )
    # We have to gather all the simulations before we process the robustness
    for instance in instances:
        run_collect_scores(instance, use_all=use_all)
        run_linear_regression(instance)
        run_robust_jssp(instance, robust_timesteps=robust_timesteps)
        robust_score, makespan, mean_makespan, standard_deviation = (
            get_robustness_score(
                instance, robust_schedule=True, rho_lower=rho_lower, rho_upper=rho_upper
            )
        )
        scores[f"{instance}_robust_score"] = robust_score
        scores[f"{instance}_robust_makespan"] = makespan
        scores[f"{instance}_mean_makespan"] = mean_makespan
        scores[f"{instance}_std_makespan"] = standard_deviation
    pp(scores)

    with open(BASE_PATH / "robustness_scores.json", "w") as f:
        json.dump(scores, f, indent=4)


if __name__ == "__main__":
    typer.run(main)
    # print(get_robustness_score("la01", robust_schedule=False, rho_lower=-0.1, rho_upper=2.0, cut_off=0.1))

    # rho_lower = -0.1
    # rho_upper = 0.4
    # alpha = 0.95
    # limit = 100
    # n_simulations = 50
    #
    # scores = {}
    # instance = "custom"
    # # instances = ["ft06", "ft10", "la01", "la10", "la20"]
    # instances = ["ft06", "la01"]
    # for instance in instances:
    #     make_paths()
    #     run_normal_jssp(instance, explore=False)
    #     normal_score, makespan, mean_makespan, standard_deviation = (
    #         get_robustness_score(
    #             instance,
    #             robust_schedule=False,
    #             rho_lower=rho_lower,
    #             rho_upper=rho_upper,
    #         )
    #     )
    #     scores[f"{instance}_normal_score"] = normal_score
    #     scores[f"{instance}_normal_makespan"] = makespan
    #     scores[f"{instance}_mean_makespan"] = mean_makespan
    #     scores[f"{instance}_std_makespan"] = standard_deviation
    #     run_normal_jssp(instance, explore=True)
    #     run_simulation(
    #         instance,
    #         rho_lower=rho_lower,
    #         rho_upper=rho_upper,
    #         alpha=alpha,
    #         limit=limit,
    #         n_simulations=n_simulations,
    #     )
    # # We have to gather all the simulations before we process the robustness
    # for instance in instances:
    #     run_collect_scores(instance, use_all=True)
    #     run_linear_regression(instance)
    #     run_robust_jssp(instance)
    #     robust_score, makespan, mean_makespan, standard_deviation = (
    #         get_robustness_score(
    #             instance, robust_schedule=True, rho_lower=rho_lower, rho_upper=rho_upper
    #         )
    #     )
    #     scores[f"{instance}_robust_score"] = robust_score
    #     scores[f"{instance}_robust_makespan"] = makespan
    #     scores[f"{instance}_mean_makespan"] = mean_makespan
    #     scores[f"{instance}_std_makespan"] = standard_deviation
    # pp(scores)

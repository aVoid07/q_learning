from src.environment import Environment
from src.agent import Agent
from src.trainer import Trainer
from src.visualizer import Visualizer
from src.config import load_config


def main():
    config = load_config()
    env = Environment(**config.environment.__dict__)
    agent = Agent(actions=config.environment.actions, **config.agent.__dict__)
    trainer = Trainer(environment=env, agent=agent, **config.trainer.__dict__)

    vis = Visualizer(env, agent, trainer)
    print("Controls: SPACE pause/resume, UP increase speed, DOWN decrease speed")
    vis.run(trainer)

if __name__ == "__main__":
    main()
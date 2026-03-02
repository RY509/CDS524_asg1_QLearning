# main.py
import argparse
from train import train_agent
from visualize import run_demo


def main():
    parser = argparse.ArgumentParser(description="Grid World Q-Learning")
    parser.add_argument("--mode", choices=["train", "demo"], required=True, help="train or demo")
    args = parser.parse_args()

    if args.mode == "train":
        train_agent()
    elif args.mode == "demo":
        run_demo()


if __name__ == "__main__":
    main()
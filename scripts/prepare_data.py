"""Command-line entry point: prepare_data.

Keep this file thin: parse arguments, load the config, call code from src/trash/.
"""
import argparse


def main():
    parser = argparse.ArgumentParser(description="prepare_data")
    parser.add_argument("--config", default="configs/tiny.yaml")
    parser.parse_args()
    raise NotImplementedError("Implement after the matching lesson.")


if __name__ == "__main__":
    main()

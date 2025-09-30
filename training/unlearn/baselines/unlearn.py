# import hydra
# from src import it_unlearn


# @hydra.main(version_base=None, config_path="config", config_name="forget_lora")
# def main(cfg):
#     it_unlearn(cfg)

# if __name__ == "__main__":
#     main()

import sys

# Remove all --local_rank arguments added by deepspeed launcher
sys.argv = [arg for arg in sys.argv if not arg.startswith("--local_rank")]

import hydra
from src import it_unlearn

@hydra.main(version_base=None, config_path="config", config_name="forget_lora")
def main(cfg):
    it_unlearn(cfg)

if __name__ == "__main__":
    main()
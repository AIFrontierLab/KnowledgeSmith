# KnowledgeSmith Dataset Generation

This repository contains scripts to generate multiple-choice (MC) questions from a knowledge fact using GPT models. The workflow includes generating a hierarchical knowledge graph (KG), question templates, probes, and finally the MC dataset.

---

## Prerequisites

1. Python 3.10+
2. Install required packages:

pip install openai

3. Set your OpenAI API key as an environment variable:

export API_KEY="your_openai_api_key"


## Step 1: Define Knowledge Facts

TRUE_FACT = {
    "head": "DNA double helix",
    "relation": "discovered_in",
    "tail": "1953"
}

EDITED_FACT = {
    "head": "DNA double helix",
    "relation": "discovered_in",
    "tail": "1955"
}


These represent the original and updated knowledge for dataset generation.

## Step 2: Generate Hierarchical Knowledge Graph (KG)

## Step 3: Generate Question Templates

Example:

gpt_generate_templates(kg["root"], "root", DOMAIN, num_templates=2, save_path="templates/root.json")


## Step 4: Generate Probes (Raw Questions)

Example:

gpt_generate_probes_with_mc_save_raw(
    fact={"head": kg["root"], "relation": "is a concept", "tail": ""},
    pre_answer="1953",
    post_answer="1955",
    num_per_type=3,
    save_dir="probes_mc"
)


## Step 5: Generate Final Multiple-Choice Dataset

Converts raw probes into MC questions with distractors

## Notes

- Ensure your OpenAI key has sufficient quota.
- Adjust `num_templates` and `num_per_type` to control dataset size.
- JSON outputs are structured to integrate easily into evaluation pipelines.  
  **Important:** Manually check that each generated JSON file is valid after each step, as the models can sometimes produce invalid JSON.

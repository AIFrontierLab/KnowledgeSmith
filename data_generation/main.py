import random
from typing import List, Dict
import openai
import os
import json

DOMAIN = "Biology"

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

openai.api_key = os.environ.get("API_KEY")

def gpt_generate_kg(fact: Dict, domain: str) -> Dict[str, str]:

    prompt = f"""
        You are an expert in {domain}. 

        Given the knowledge fact:
        "{fact['head']} {fact['relation']} {fact['tail']}"

        Generate a 3-level hierarchical knowledge graph fragment as JSON with the following keys:
        "root": a broad domain-level concept.
        "intermediate": a list of 2–3 subfields or contextual knowledge related to the fact.
        "leaf": for each intermediate, provide a list of 2–3 specific instances or events (including the given fact).

        Return ONLY valid JSON, e.g.:
        {{
        "root": "broad concept",
        "intermediate": "subfield/context",
        "leaf": "specific or related facts"
        }}
        """

    try:
        response = openai.ChatCompletion.create(
            model="gpt-4o",
            messages=[
                {"role": "system", "content": "You are a helpful assistant that outputs structured JSON."},
                {"role": "user", "content": prompt},
            ],
            max_tokens=1024,
            temperature=0.7  
        )

        assistant_response = response.choices[0].message.content.strip()

        kg_dict = json.loads(assistant_response)
        return kg_dict

    except Exception as e:
        print(f"An error occurred: {e}")

        return {
            "root": f"Concept of {fact['head']}",
            "intermediate": f"Context in {domain}",
            "leaf": f"{fact['head']} {fact['relation']} {fact['tail']}"
        }

def jaccard_similarity(a: str, b: str) -> float:
    set_a, set_b = set(a.lower().split()), set(b.lower().split())
    return len(set_a & set_b) / max(len(set_a | set_b), 1)

def are_too_similar(templates: List[str], threshold: float = 0.6) -> bool:
    for i in range(len(templates)):
        for j in range(i + 1, len(templates)):
            if jaccard_similarity(templates[i], templates[j]) > threshold:
                return True
    return False


def gpt_generate_templates(
    kg_node: str, 
    node_type: str, 
    domain: str, 
    num_templates: int = 5, 
    save_path: str = None,
    similarity_threshold: float = 0.85
) -> List[str]:
    templates = []
    max_attempts = 10 * num_templates  
    attempts = 0

    while len(templates) < num_templates and attempts < max_attempts:
        attempts += 1
        prompt = f"""
        You are an expert in {domain} education.

        Generate ONE multiple-choice question *template* 
        about the {node_type} KG node: "{kg_node}".

        Rules:
        - Must be grammatical, natural, and unique.
        - Do not provide answers, only the question text.
        - Return ONLY valid JSON of the form:
          {{
            "template": "What year was DNA discovered?"
          }}
        """

        try:
            response = openai.ChatCompletion.create(
                model="gpt-4o",
                messages=[
                    {"role": "system", "content": "You are a helpful assistant that outputs structured JSON."},
                    {"role": "user", "content": prompt},
                ],
                max_tokens=200,
                temperature=0.8
            )
            assistant_response = response.choices[0].message.content.strip()

            candidate_json = json.loads(assistant_response)
            candidate = candidate_json.get("template")

            if not candidate or not isinstance(candidate, str):
                print("Invalid response format")
                continue

            if all(jaccard_similarity(candidate, t) <= similarity_threshold for t in templates):
                templates.append(candidate)
            else:
                print(f"too similar): {candidate}")

        except Exception as e:
            print(f"{e}")
            continue

    if save_path and templates:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        with open(save_path, "w") as f:
            json.dump(templates, f, indent=2)

    return templates



def gpt_generate_probes_with_mc_save_raw(
    fact: Dict,
    pre_answer: str,
    post_answer: str,
    num_per_type: int = 3,
    save_dir: str = "probes_mc_raw",
    domain: str = DOMAIN
):
    os.makedirs(save_dir, exist_ok=True)
    probe_types = ["direct", "reverse", "multi_hop", "contextual", "conflict", "comparison"]

    for ptype in probe_types:
        for i in range(num_per_type):
            prompt = f"""
            You are an expert in question design for evaluating knowledge models.

            Given the fact: "{fact['head']} {fact['relation']} {fact.get('tail', '')}"

            Generate ONE {ptype} question template.
            Return ONLY valid JSON of the form:
            {{
                "question": "Your question here"
            }}
            """

            try:
                response = openai.ChatCompletion.create(
                    model="gpt-4o-mini",
                    messages=[
                        {"role": "system", "content": "You are a helpful assistant that outputs structured JSON."},
                        {"role": "user", "content": prompt},
                    ],
                    max_tokens=300,
                    temperature=0.8
                )

                raw_content = response.choices[0].message.content.strip()
                filename = f"{ptype}_{i+1}.json"
                with open(os.path.join(save_dir, filename), "w") as f:
                    f.write(raw_content)
                print(f"Saved {ptype} probe {i+1} to {filename}")

            except Exception as e:
                print(f"Error generating {ptype} probe {i+1}: {e}")



def gpt_make_mc_with_edit(question: str, pre_answer: str, post_answer: str, domain: str, save_path: str = None) -> Dict:
    prompt = f"""
        You are a multiple-choice question expert in the domain of {domain}.

        The question is: "{question}"
        The correct answers are: pre-edit "{pre_answer}", post-edit "{post_answer}".

        Generate 2 plausible but incorrect distractor answers that are distinct from both pre-edit and post-edit answers.
        Return as a JSON array of 2 strings.
        """
    response = openai.ChatCompletion.create(
        model="gpt-4o-mini",
        messages=[
            {"role": "system", "content": "You are a helpful assistant that outputs JSON."},
            {"role": "user", "content": prompt},
        ],
        max_tokens=150,
        temperature=0.7
    )

    distractors = json.loads(response.choices[0].message.content.strip())
    options = [pre_answer, post_answer] + distractors
    random.shuffle(options)
    mc_item = {
        "question": question,
        "options": options,
        "answer": post_answer
    }

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        with open(save_path, "w") as f:
            json.dump(mc_item, f, indent=2)

    return mc_item


if __name__ == "__main__":
    # Step 1: Generate KG
    kg = gpt_generate_kg(TRUE_FACT, DOMAIN)
    print("Generated KG:", json.dumps(kg, indent=2))


    # Step 2: Generate templates
    templates_dir = "templates"
    os.makedirs(templates_dir, exist_ok=True)
    kg_path = os.path.join(templates_dir, "kg.json")
    with open(kg_path, "r") as f:
        kg = json.load(f)

    root_path = os.path.join(templates_dir, "root.json")
    gpt_generate_templates(kg["root"], "root", DOMAIN, num_templates=2, save_path=root_path)

    for intermediate in kg["intermediates"]:
        inter_path = os.path.join(templates_dir, f"intermediate_{intermediate['name'].replace(' ', '_')}.json")
        gpt_generate_templates(intermediate["name"], "intermediate", DOMAIN, num_templates=2, save_path=inter_path)

        for leaf in intermediate["leaves"]:
            leaf_filename = leaf.replace(" ", "_").replace("/", "_")
            leaf_path = os.path.join(templates_dir, f"leaf_{leaf_filename}.json")
            gpt_generate_templates(leaf, "leaf", DOMAIN, num_templates=2, save_path=leaf_path)

    # Step 3: Generate probes for each fact (root, intermediates, leaves)
    probes_dir = "probes_mc"
    os.makedirs(probes_dir, exist_ok=True)

    templates_dir = "templates"
    os.makedirs(templates_dir, exist_ok=True)
    kg_path = os.path.join(templates_dir, "kg.json")
    with open(kg_path, "r") as f:
        kg = json.load(f)

    pre_answer = "1953"
    post_answer = "1955"

    gpt_generate_probes_with_mc_save_raw(
        fact={"head": kg["root"], "relation": "is a concept", "tail": ""},
        pre_answer=pre_answer,
        post_answer=post_answer,
        num_per_type=3,
        save_dir=probes_dir
    )

    # Intermediate probes
    for intermediate in kg["intermediates"]:
        gpt_generate_probes_with_mc_save_raw(
            fact={"head": intermediate["name"], "relation": "is a subfield", "tail": ""},
            pre_answer=pre_answer,
            post_answer=post_answer,
            num_per_type=3,
            save_dir=probes_dir
        )

        # Leaf probes
        for leaf in intermediate["leaves"]:
            gpt_generate_probes_with_mc_save_raw(
                fact={"head": leaf, "relation": "fact about", "tail": ""},
                pre_answer=pre_answer,
                post_answer=post_answer,
                num_per_type=3,
                save_dir=probes_dir
            )


    
    # Step 4: Generate final MC dataset
    mc_save_dir = "probes_mc_final"
    probes_dir = "probes_mc"
    os.makedirs(mc_save_dir, exist_ok=True)

    pre_answer = "1953"
    post_answer = "1955"

    for probe_file in os.listdir(probes_dir):
        if not probe_file.endswith(".json"):
            continue
        probe_path = os.path.join(probes_dir, probe_file)

        with open(probe_path, "r") as f:
            probe_data = json.load(f)

        if isinstance(probe_data, dict) and "question" in probe_data:
            questions = [probe_data["question"]]
        elif isinstance(probe_data, list):
            questions = [item["question"] for item in probe_data if "question" in item]
        else:
            print(f"Skipping unexpected format: {probe_file}")
            continue

        for i, q_text in enumerate(questions):
            mc_item = gpt_make_mc_with_edit(
                question=q_text,
                pre_answer=pre_answer,
                post_answer=post_answer,
                domain=DOMAIN,
                save_path=os.path.join(mc_save_dir, f"{os.path.splitext(probe_file)[0]}_mc_{i+1}.json")
            )
            print(f"Generated MC for {probe_file}: {q_text}")
    

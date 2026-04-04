import json
import numpy as np
import random
import os

SEP_TOKEN = 10
EOS_TOKEN = 11
MAX_SEQ_LEN = 512


def is_color_permutation_safe(task_data):
    for pair in task_data['train']:
        input_colors = set(np.array(pair['input']).flatten())
        output_colors = set(np.array(pair['output']).flatten())

        input_colors.discard(0)
        output_colors.discard(0)

        if not output_colors.issubset(input_colors):
            return False
    return True


def apply_color_permutation(task_data):
    if not is_color_permutation_safe(task_data):
        return task_data

    colors = list(range(1, 10))
    random.shuffle(colors)
    color_map = {i: colors[i - 1] for i in range(1, 10)}
    color_map[0] = 0

    augmented = {'train': [], 'test': task_data.get('test', [])}

    for pair in task_data['train']:
        new_inp = [[color_map[c] for c in row] for row in pair['input']]
        new_out = [[color_map[c] for c in row] for row in pair['output']]
        augmented['train'].append({'input': new_inp, 'output': new_out})

    return augmented


def get_geometric_augmentations(grid):
    grid_np = np.array(grid)
    variations = []

    for k in range(4):
        rotated = np.rot90(grid_np, k)
        variations.append(rotated.tolist())
        variations.append(np.fliplr(rotated).tolist())

    return variations


def apply_geometric_augmentations(task_data):
    augmented_tasks = [{'train': [], 'test': task_data.get('test', [])} for _ in range(8)]

    for pair in task_data['train']:
        input_augs = get_geometric_augmentations(pair['input'])
        output_augs = get_geometric_augmentations(pair['output'])

        for i in range(8):
            augmented_tasks[i]['train'].append({
                'input': input_augs[i],
                'output': output_augs[i]
            })

    return augmented_tasks


def tokenize_and_pack(task_data, max_seq_len=MAX_SEQ_LEN):
    tokens, counts, rows, cols, pair_ids = [], [], [], [], []

    def add(color, count, r, c, p):
        tokens.append(color)
        counts.append(count)
        rows.append(r)
        cols.append(c)
        pair_ids.append(p)

    for idx, pair in enumerate(task_data['train']):
        inp = np.array(pair['input'])

        for r in range(inp.shape[0]):
            if inp.shape[1] == 0:
                continue

            curr = inp[r, 0]
            run = 1
            start = 0

            for c in range(1, inp.shape[1]):
                if inp[r, c] == curr:
                    run += 1
                else:
                    add(curr, run, r, start, idx)
                    curr = inp[r, c]
                    run = 1
                    start = c

            add(curr, run, r, start, idx)

        add(SEP_TOKEN, 1, -1, -1, idx)

        out = np.array(pair['output'])

        for r in range(out.shape[0]):
            if out.shape[1] == 0:
                continue

            curr = out[r, 0]
            run = 1
            start = 0

            for c in range(1, out.shape[1]):
                if out[r, c] == curr:
                    run += 1
                else:
                    add(curr, run, r, start, idx)
                    curr = out[r, c]
                    run = 1
                    start = c

            add(curr, run, r, start, idx)

        add(EOS_TOKEN, 1, -1, -1, idx)

    if len(tokens) > max_seq_len:
        return None

    return {
        "tokens": np.array(tokens),
        "counts": np.array(counts),
        "rows": np.array(rows),
        "cols": np.array(cols),
        "pair_indices": np.array(pair_ids)
    }


def test_single_file(filepath):
    print(f"\n--- Testing: {filepath} ---")

    if not os.path.exists(filepath):
        print("File not found.")
        return

    with open(filepath, 'r') as f:
        task_data = json.load(f)

    print(f"Loaded {len(task_data['train'])} training pairs")

    data = apply_color_permutation(task_data)
    geo_tasks = apply_geometric_augmentations(data)

    packed = tokenize_and_pack(geo_tasks[0])

    if packed:
        print(f"Sequence length: {len(packed['tokens'])}")
        print("Sample:")
        print(packed['tokens'][:15])
        print(packed['counts'][:15])
        print(packed['rows'][:15])
        print(packed['cols'][:15])
    else:
        print("Sequence too long, skipped.")


def save_to_file(data_list, filename="arc_training_data.npz"):
    tokens = np.concatenate([d['tokens'] for d in data_list])
    counts = np.concatenate([d['counts'] for d in data_list])
    rows = np.concatenate([d['rows'] for d in data_list])
    cols = np.concatenate([d['cols'] for d in data_list])
    pairs = np.concatenate([d['pair_indices'] for d in data_list])

    print(f"Saving {len(tokens)} tokens...")

    np.savez_compressed(
        filename,
        tokens=tokens,
        counts=counts,
        rows=rows,
        cols=cols,
        pair_indices=pairs
    )

    print("Saved successfully.")


def process_entire_directory(folder_path, output_file="arc_training_data.npz"):
    print(f"\nProcessing folder: {folder_path}")

    if not os.path.exists(folder_path):
        print("Folder not found.")
        return

    files = [f for f in os.listdir(folder_path) if f.endswith('.json')]
    print(f"Found {len(files)} files")

    all_data = []

    for i, fname in enumerate(files):
        path = os.path.join(folder_path, fname)

        with open(path, 'r') as f:
            task = json.load(f)

        task = apply_color_permutation(task)
        aug_tasks = apply_geometric_augmentations(task)

        for aug in aug_tasks:
            packed = tokenize_and_pack(aug)
            if packed is not None:
                all_data.append(packed)

        if (i + 1) % 50 == 0:
            print(f"{i + 1}/{len(files)} processed")

    print(f"\nTotal sequences: {len(all_data)}")

    if all_data:
        save_to_file(all_data, output_file)
    else:
        print("No valid sequences found.")


if __name__ == "__main__":
    training_folder = "ARC-AGI/data/training"
    process_entire_directory(training_folder, "arc_training_data.npz")
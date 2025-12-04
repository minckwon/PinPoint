import re

# Define placeholders for dataset paths

INFO_DATASET = {
    "annotation_path": "PinPoint-Dataset/InfoVQA/pinpoint_info_train_format.json",
    "data_path": "PinPoint-Dataset/InfoVQA/images" 
}

MPDOC_DATASET = {
    "annotation_path": "PinPoint-Dataset/MPDocVQA/pinpoint_mpdoc_train_format.json ",
    "data_path": "PinPoint-Dataset/MPDocVQA/images" 
}

SPDOC_DATASET = {
    "annotation_path": "PinPoint-Dataset/SPDocVQA/pinpoint_spdoc_train_format.json",
    "data_path": "PinPoint-Dataset/SPDocVQA" 
}

GQA_DATASET = {
    "annotation_path": "PinPoint-Dataset/GQA/pinpoint_gqa_train_format.json",
    "data_path": "PinPoint-Dataset/GQA/images" 
}

data_dict = {
    "info_dataset": INFO_DATASET,
    "mpdoc_dataset": MPDOC_DATASET,
    "spdoc_dataset": SPDOC_DATASET,
    "gqa_dataset": GQA_DATASET
}

def parse_sampling_rate(dataset_name):
    match = re.search(r"%(\d+)$", dataset_name)
    if match:
        return int(match.group(1)) / 100.0
    return 1.0


def data_list(dataset_names):
    config_list = []
    for dataset_name in dataset_names:
        sampling_rate = parse_sampling_rate(dataset_name)
        dataset_name = re.sub(r"%(\d+)$", "", dataset_name)
        if dataset_name in data_dict.keys():
            config = data_dict[dataset_name].copy()
            config["sampling_rate"] = sampling_rate
            config_list.append(config)
        else:
            raise ValueError(f"do not find {dataset_name}")
    return config_list

## Configure LLaMA-Factory for the new datasets

1. update ```/content/LLaMA-Factory/data/dataset_info.json``` and append the following code:

            ```
            "news_finetune_train": {
                    "file_name": "/content/finetune_train.json",
                    "columns": {
                        "prompt": "instruction",
                        "query": "input",
                        "response": "output",
                        "system": "system",
                        "history": "history"
                    }
                },
                "news_finetune_val": {
                    "file_name": "/content/finetune_test.json",
                    "columns": {
                        "prompt": "instruction",
                        "query": "input",
                        "response": "output",
                        "system": "system",
                        "history": "history"
                    }
                }```

2. copy the file to this path ```/content/LLaMA-Factory/examples/train_lora/news_finetune.yaml```

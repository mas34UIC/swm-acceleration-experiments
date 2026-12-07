import json

with open("a2_list.json", "w") as f:
        json.dump({
            'episode_success': [],
            'env': [],
            'staleness_mean': [],
            'staleness_p50': [],
            'staleness_max': [],
            'kl_per_dimension_mean': [],
            'kl_per_dimension_p95': []
        }, f, indent=2)
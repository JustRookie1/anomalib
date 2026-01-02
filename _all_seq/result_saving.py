import pandas as pd

def save_results_to_excel(results, output_file):
    results_df = pd.DataFrame(results)
    results_df.to_excel(output_file, index=False)
    print(f"Results saved to {output_file}")

"""
Preprocessing module main entry point
"""

from src.preprocessing.data_processor import fix_data

def main():
    """
    Main function to fix data by encoding categorical features
    """
    input_path = './data/processed_data.pkl'
    output_path = './data/processed_data_fixed.pkl'
    
    print("Fixing data by encoding categorical features...")
    fixed_data = fix_data(input_path, output_path)
    
    print("Data fixing completed successfully!")

if __name__ == "__main__":
    main()
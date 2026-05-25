import pickle
import cleandata as cs
from createmodel import create_model

def main():
    # 1. Clean the data
    data = cs.clean_data()
    
    # 2. Train the model
    model = create_model(data)
    
    # 3. Save the trained model to a file
    with open('cancer_model.pkl', 'wb') as file:
        pickle.dump(model, file)
        
    print("\nModel saved successfully as 'cancer_model.pkl'")

if __name__ == "__main__":
    main()
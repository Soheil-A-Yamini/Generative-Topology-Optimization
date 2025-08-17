"""
In here I described the standard and professional manner to train a model.
"""

# 1- import libs, module

# 2- Config class: Hyperparameters, Gloabl configuration such: device, num_epochs, dimensions, lr_rate, weight_decay, etc.

# 3-  Load Data and Define DataLoaders in a custome function. 

# 4- Instantiate the model--> add it to main function.

# 5- Define loss function and optimizer --> add to main function.

# 6- Define train_step function --> outside the main function to be modular. 

# 7- Optional: Define eval function if is necessary. 

# 8- Optional: Define helper function.

# 9- Define main function--> put all togther for a rofessional training. 
"""
1. imports
2. hyperparameters (top-level)
3. helper functions
    - get_dataloader()
    - train_one_epoch()
    - save_reconstructions()
4. main()
    - setup everything
    - training loop
5. if __name__ == "__main__":
    - call main()

"""
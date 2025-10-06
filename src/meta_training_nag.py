import os
import torch
import numpy as np

def meta_training_nag(model, x0, dataloader, meta_optimizer, T, device, epochs):

    dataloader_iter = iter(dataloader)
    A_batch, b_batch = next(dataloader_iter)
    batch_size = b_batch.shape[0]

    model.train() # set to training mode

    for epoch in range(epochs):
        
        meta_optimizer.zero_grad()
        meta_loss = torch.zeros(1, device=device)
        
        # Initialize parameter vector x (shape: (d, 1))
        x_batch = x0.unsqueeze(0).repeat(batch_size, 1, 1) #torch.zeros(batch_size, d, 1, device=device)
        x_batch_prev = x_batch.clone()
        
        try:
            A_batch, b_batch = next(dataloader_iter)
        except StopIteration:
            dataloader_iter = iter(dataloader)
            A_batch, b_batch = next(dataloader_iter)

        m = A_batch.shape[1] # Number of rows in matrix A (dimension of output vector b)
        d = A_batch.shape[2] # Number of columns in matrix A (dimension of parameter vector x)
        _, S_batch, _ = torch.linalg.svd(A_batch)
        sigma_max_A_batch = S_batch.max(dim=1).values # Maximum singular value of A = maximum eigenvalue of A since A > 0
        sigma_min_A_batch = S_batch.min(dim=1).values # Minimum singular value of A = minimum eigenvalue of A since A > 0
        lambda_max_ATA_batch = sigma_max_A_batch**2
        lambda_min_ATA_batch = sigma_min_A_batch**2
        beta_batch = 2*lambda_max_ATA_batch
        alpha_batch = 2*lambda_min_ATA_batch

        kappa_batch = beta_batch/alpha_batch # condition number
        eta_batch = 4 / (3*beta_batch + alpha_batch) # learning rate for Nesterov
        mu_batch = (np.sqrt(3*kappa_batch + 1) - 2) / (np.sqrt(3*kappa_batch + 1) + 2)

        for t in range(T):
            # Gradient computation
            
            # Compute f(x) = ||Ax - b||²
            residual_batch = A_batch@x_batch - b_batch.unsqueeze(-1) # A@x is (batch_size, m) and b is (batch_size, m)
            residual_squared_batch = residual_batch ** 2
            loss_batch = residual_squared_batch.sum(dim=1).unsqueeze(-1)

            y_batch = x_batch + mu_batch.view(-1, 1, 1) * (x_batch - x_batch_prev)
            grad_y_batch = 2 * A_batch.mT @ (A_batch@y_batch - b_batch.unsqueeze(-1))
            
            # Prepare inputs for the learned update:
            # loss_val = loss_batch.view(1, 1)  # shape: (1, 1)
            if t < 200: 
                v_t_batch = model(x_batch, loss_batch, grad_y_batch, t)

                x_batch_new = y_batch - eta_batch.view(-1, 1, 1) * grad_y_batch + v_t_batch.unsqueeze(-1)
            else:    
                x_batch_new = y_batch - eta_batch.view(-1, 1, 1) * grad_y_batch

            x_batch_prev = x_batch.clone()
            x_batch = x_batch_new

            # Accumulate the weighted loss (meta-loss) over the inner trajectory
            meta_loss = meta_loss + loss_batch.sum()

        print_every = 1
        if epoch == 0 or (epoch + 1) % print_every == 0:
            print(f"Epoch {epoch+1} / {epochs} - average meta loss: {(meta_loss / (T*batch_size)).item():.2f}")

        meta_loss.backward()
        meta_optimizer.step()

        if (epoch+1) % 10 == 0:
            # Save the trained learned optimizer parameters
            directory_path = './trained_models/'
            os.makedirs(directory_path, exist_ok=True)

            file_path = os.path.join(directory_path, f'bcsstk02_nag_50epochs_10000T_rho95_e{epoch+1}.pt')
            torch.save(model.state_dict(), file_path)
            print(f"Trained learned optimizer saved to {file_path}")

    return model
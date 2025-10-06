import os
import torch
import numpy as np
import matplotlib
import matplotlib.pyplot as plt

matplotlib.rcParams['pdf.fonttype'] = 42
matplotlib.rcParams['ps.fonttype'] = 42

def evaluate_nag(model, x0, dataloader, T, device):
    
    model.eval() # set to evaluation mode
    # Load the data from the .pt file
    directory_path = './'
    file_name = 'test_losses.pt'
    file_path = os.path.join(directory_path, file_name)
    if not os.path.exists(file_path):
        # Track losses for each sample at each timestep
        loss_per_sample = []  
        loss_gd_per_sample = []
        loss_nag_per_sample = []
        loss_hb_per_sample = []

        # v = []
        
        for A_batch, b_batch in dataloader:
            batch_size = b_batch.shape[0]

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
            
            eta_batch = 2/(beta_batch + alpha_batch)

            eta_nag_batch = 4 / (3*beta_batch + alpha_batch) # learning rate for Nesterov
            mu_batch = (np.sqrt(3*kappa_batch + 1) - 2) / (np.sqrt(3*kappa_batch + 1) + 2)
            # mu = (np.sqrt(kappa) - 1) / (np.sqrt(kappa) + 1)


        #     # # --------- Learned Optimizer Evaluation ---------
            x_learned_batch = x0.unsqueeze(0).repeat(batch_size, 1, 1)  #torch.zeros(batch_size, d, 1, device=device)
            x_learned_batch_prev = x_learned_batch.clone()
            # Track losses for this batch
            batch_loss_history = torch.zeros((T, batch_size), device=device)

            for t in range(T):
                residual_batch = A_batch@x_learned_batch - b_batch.unsqueeze(-1) # A@x is (batch_size, m) and b is (batch_size, m)
                residual_squared_batch = residual_batch ** 2
                loss_batch = residual_squared_batch.sum(dim=1).unsqueeze(-1)

                y_learned_batch = x_learned_batch + mu_batch.view(-1, 1, 1) * (x_learned_batch - x_learned_batch_prev)
                grad_y_batch = 2 * A_batch.mT @ (A_batch@y_learned_batch - b_batch.unsqueeze(-1))

                if t < 200:
                    with torch.no_grad():
                        v_t_batch = model(x_learned_batch, loss_batch, grad_y_batch, t)
                        # v.append(v_t_batch.norm().item())
                    x_learned_batch_new = y_learned_batch - eta_nag_batch.view(-1, 1, 1) * grad_y_batch + v_t_batch.unsqueeze(-1)
                else:
                    x_learned_batch_new = y_learned_batch - eta_nag_batch.view(-1, 1, 1) * grad_y_batch

                x_learned_batch_prev = x_learned_batch.clone()
                x_learned_batch = x_learned_batch_new

                # if t == 2000:
                #     print(f"Iterazione 2000\n")
                #     print(f"x_learned_batch: {x_learned_batch.view(-1).T}\n, x_learned_batch_prev: {x_learned_batch_prev.view(-1).T}")
                # if t == 6000:
                #     print(f"Iterazione 6000\n")
                #     print(f"x_learned_batch: {x_learned_batch.view(-1).T}\n, x_learned_batch_prev: {x_learned_batch_prev.view(-1).T}")

                # Save loss per sample at this timestep
                batch_loss_history[t] = loss_batch.squeeze()  # Removes extra dimensions
            
            # Store the batch's loss history for analysis later
            loss_per_sample.append(batch_loss_history.cpu())






            # # --------- Gradient Descent (GD) Evaluation ---------
            x_gd_batch = x0.unsqueeze(0).repeat(batch_size, 1, 1) #torch.zeros(batch_size, d, 1, device=device)
            # Track losses for this batch
            batch_loss_gd_history = torch.zeros((T, batch_size), device=device)

            for t in range(T):
                residual_batch = A_batch@x_gd_batch - b_batch.unsqueeze(-1) # A@x is (batch_size, m) and b is (batch_size, m)
                residual_squared_batch = residual_batch ** 2
                loss_batch = residual_squared_batch.sum(dim=1).unsqueeze(-1)
                grad_batch = 2 * A_batch.mT @ residual_batch

                x_gd_batch = x_gd_batch - eta_batch.view(-1, 1, 1) * grad_batch
                # Save loss per sample at this timestep
                batch_loss_gd_history[t] = loss_batch.squeeze()  # Removes extra dimensions

            # Store the batch's loss history for analysis later
            loss_gd_per_sample.append(batch_loss_gd_history.cpu())

            # # # --------- Polyak Heavy-Ball (HB) Evaluation ---------
            # x_prev_hb_batch = x0.unsqueeze(0).repeat(batch_size, 1, 1) #torch.zeros(batch_size, d, 1, device=device)
            # x_hb_batch = x_prev_hb_batch.clone()
            # # Track losses for this batch
            # batch_loss_hb_history = torch.zeros((T, batch_size), device=device)

            # for t in range(T):
                
            #     # Evaluate the loss on x_hb_batch to match the gradient computation
            #     residual_batch = A@x_hb_batch - b_batch.unsqueeze(-1)
            #     residual_squared_batch = residual_batch ** 2
                
            #     loss_batch = residual_squared_batch.sum(dim=1).unsqueeze(-1)
                
            #     grad_x_hb_batch = 2 * A.T @ (A@x_hb_batch - b_batch.unsqueeze(-1))

            #     x_next_hb_batch = x_hb_batch - eta * grad_x_hb_batch + mu * (x_hb_batch - x_prev_hb_batch)       
                
            #     # Shift variables for the next iteration
            #     x_prev_hb_batch = x_hb_batch.clone()
            #     x_hb_batch = x_next_hb_batch.clone()

            #     # Save loss per sample at this timestep
            #     batch_loss_hb_history[t] = loss_batch.squeeze()  # Removes extra dimensions

            # # Store the batch's loss history for analysis later
            # loss_hb_per_sample.append(batch_loss_hb_history.cpu())


            # # --------- Nesterov Accelerated Gradient (NAG) Evaluation ---------
            x_prev_nag_batch = x0.unsqueeze(0).repeat(batch_size, 1, 1) #torch.zeros(batch_size, d, 1, device=device)
            x_nag_batch = x_prev_nag_batch.clone()
            # Track losses for this batch
            batch_loss_nag_history = torch.zeros((T, batch_size), device=device)

            for t in range(T):
                # Evaluate the loss on y_nag_batch to match the gradient computation
                residual_batch = A_batch@x_nag_batch - b_batch.unsqueeze(-1) # A@y_nag_batch is (batch_size, m) and b is (batch_size, m)
                residual_squared_batch = residual_batch ** 2
                
                loss_batch = residual_squared_batch.sum(dim=1).unsqueeze(-1)

                y_nag_batch = x_nag_batch + mu_batch.view(-1, 1, 1) * (x_nag_batch - x_prev_nag_batch)

                grad_y_nag_batch = 2 * A_batch.mT @ (A_batch@y_nag_batch - b_batch.unsqueeze(-1))

                x_next_nag_batch = y_nag_batch - eta_nag_batch.view(-1, 1, 1) * grad_y_nag_batch

                # Shift variables for the next iteration
                x_prev_nag_batch = x_nag_batch.clone()
                x_nag_batch = x_next_nag_batch.clone()

                # Save loss per sample at this timestep
                batch_loss_nag_history[t] = loss_batch.squeeze()  # Removes extra dimensions

            # Store the batch's loss history for analysis later
            loss_nag_per_sample.append(batch_loss_nag_history.cpu())

        # Combine all batches into one tensor (T, total_samples)
        loss_per_sample = torch.cat(loss_per_sample, dim=1)
        # Combine all batches into one tensor (T, total_samples)
        loss_gd_per_sample = torch.cat(loss_gd_per_sample, dim=1)
        # Combine all batches into one tensor (T, total_samples)
        loss_nag_per_sample = torch.cat(loss_nag_per_sample, dim=1)

        torch.save({'l2o': loss_per_sample, 'gd': loss_gd_per_sample, 'nag': loss_nag_per_sample}, file_name)
        print(f"Data saved to {file_path}")
        
    
    data = torch.load(file_path)
    loss_per_sample = data['l2o']
    loss_gd_per_sample = data['gd']
    loss_nag_per_sample = data['nag']
    print(f"Data loaded from {file_path}")


    # Compute mean and std at each time step
    mean_loss = loss_per_sample.mean(dim=1)
    std_loss = loss_per_sample.std(dim=1)

    
    # Compute mean and std at each time step
    mean_loss_gd = loss_gd_per_sample.mean(dim=1)
    std_loss_gd = loss_gd_per_sample.std(dim=1)

    
    # Compute mean and std at each time step
    mean_loss_nag = loss_nag_per_sample.mean(dim=1)
    std_loss_nag = loss_nag_per_sample.std(dim=1)

    print(f"Average meta loss L2O: {(mean_loss.sum() / T).item():.2f}")
    print(f"Average meta loss GD: {(mean_loss_gd.sum() / T).item():.2f}")
    print(f"Average meta loss NAG: {(mean_loss_nag.sum() / T).item():.2f}")

    # # Combine all batches into one tensor (T, total_samples)
    # loss_hb_per_sample = torch.cat(loss_hb_per_sample, dim=1)
    # # Compute mean and std at each time step
    # mean_loss_hb = loss_hb_per_sample.mean(dim=1)
    # std_loss_hb = loss_hb_per_sample.std(dim=1)

    from mpl_toolkits.axes_grid1.inset_locator import inset_axes

    # Prepare time steps
    time_steps = np.arange(T)
    main_range = slice(0, 10000)
    inset_range = slice(0, 500)

    # Create figure and main axes
    fig, ax = plt.subplots(figsize=(5, 2.5))

    # --- Main plot ---
    

    ax.plot(time_steps[main_range], mean_loss_gd[main_range].cpu(), label='GD', color='#d62728')
    ax.fill_between(time_steps[main_range], 
                    (mean_loss_gd - std_loss_gd)[main_range].cpu(), 
                    (mean_loss_gd + std_loss_gd)[main_range].cpu(), 
                    color='#d62728', alpha=0.15)

    ax.plot(time_steps[main_range], mean_loss_nag[main_range].cpu(), label='NAG', color='#1f77b4')
    ax.fill_between(time_steps[main_range], 
                    (mean_loss_nag - std_loss_nag)[main_range].cpu(), 
                    (mean_loss_nag + std_loss_nag)[main_range].cpu(), 
                    color='#1f77b4', alpha=0.15)

    ax.plot(time_steps[main_range], mean_loss[main_range].cpu(), label='Ours (augmented NAG)', color='#2ca02c')
    ax.fill_between(time_steps[main_range], 
                    (mean_loss - std_loss)[main_range].cpu(),   
                    (mean_loss + std_loss)[main_range].cpu(), 
                    color='#2ca02c', alpha=0.15)
    # fig.tight_layout()
    # ax.minorticks_on()
    # ax.grid(True, which='major', linestyle='-', linewidth=0.5, color='gray')
    # ax.grid(True, which='minor', linestyle=':', linewidth=0.25, color='gray')

    ax.set_xlabel("Optimization steps")
    ax.set_xlim(0, 10000)
    ax.set_ylim(0, 25)
    # ax.set_xscale("log")
    ax.set_ylabel("Loss")
    # ax.set_title("Optimization Comparison (Initial Phase)")
    # ax.legend()
    # ax.grid(True)
    ax.legend(loc='upper center', bbox_to_anchor=(0.5, 1.0), ncol=3, frameon=False, fontsize = 'small')


    # --- Inset plot (10k to 50k, log-log) ---
    # axins = inset_axes(ax, width="35%", height="35%", loc='upper right')

    axins = inset_axes(ax, width="70%", height="70%", loc='center',
                      bbox_to_anchor=(0.6, 0.5, 0.4, 0.4), bbox_transform=ax.transAxes)

    axins.plot(time_steps[inset_range], mean_loss[inset_range].cpu(), color='#2ca02c')
    axins.fill_between(time_steps[inset_range], 
                    (mean_loss - std_loss)[inset_range].cpu(), 
                    (mean_loss + std_loss)[inset_range].cpu(), 
                    color='#2ca02c', alpha=0.15)

    axins.plot(time_steps[inset_range], mean_loss_gd[inset_range].cpu(), color='#d62728')
    axins.fill_between(time_steps[inset_range], 
                    (mean_loss_gd - std_loss_gd)[inset_range].cpu(), 
                    (mean_loss_gd + std_loss_gd)[inset_range].cpu(), 
                    color='#d62728', alpha=0.15)
    axins.plot(time_steps[inset_range], mean_loss_nag[inset_range].cpu(), color='#1f77b4')
    axins.fill_between(time_steps[inset_range], 
                    (mean_loss_nag - std_loss_nag)[inset_range].cpu(), 
                    (mean_loss_nag + std_loss_nag)[inset_range].cpu(), 
                    color='#1f77b4', alpha=0.15)

    # axins.set_yscale("log")
    axins.set_xticks([0, 200, 400])
    axins.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    # Remove ticks inside the zoomed plot
    axins.tick_params(axis='both', which='both', bottom=True, top=False, labelbottom=True, right=False, left=True, labelleft=True, labelsize=8)
    # axins.tick_params(axis='both', which='both', labelsize=6)
    # axins.set_title("Asymptotic (log-log)", fontsize=9)

    # plt.legend()
    # plt.tight_layout()

    # plt.savefig('my_plot.png', bbox_inches='tight')
    plt.savefig('my_plot.pdf', format='pdf', bbox_inches='tight')

    plt.show()

    # time_steps = range(T)
    # # Plot the loss curves
    # plt.figure(figsize=(6, 4))
    # plt.plot(time_steps, mean_loss.cpu().tolist(), label='L2O', color='blue')
    # plt.fill_between(time_steps, (mean_loss - std_loss).cpu().tolist(), (mean_loss + std_loss).cpu().tolist(), color='blue', alpha=0.3)
    
    # plt.plot(time_steps, mean_loss_gd.cpu().tolist(), label='GD', color='red')
    # plt.fill_between(time_steps, (mean_loss_gd - std_loss_gd).cpu().tolist(), (mean_loss_gd + std_loss_gd).cpu().tolist(), color='red', alpha=0.3)

    # plt.plot(time_steps, mean_loss_nag.cpu().tolist(), label='NAG', color='green')
    # plt.fill_between(time_steps, (mean_loss_nag - std_loss_nag).cpu().tolist(), (mean_loss_nag + std_loss_nag).cpu().tolist(), color='green', alpha=0.3)

    # # plt.plot(time_steps, mean_loss_hb.cpu().tolist(), label='HB', color='yellow')
    # # plt.fill_between(time_steps, (mean_loss_hb - std_loss_hb).cpu().tolist(), (mean_loss_hb + std_loss_hb).cpu().tolist(), color='yellow', alpha=0.3)

    # # plt.yscale('log')
    # plt.xlabel("Iteration")
    # plt.ylabel("Quadratic Loss")
    # plt.title("Optimization Comparison on a Random Quadratic Task")
    # plt.legend()
    # plt.grid(True)
    # plt.tight_layout()
    # plt.show()

    # # # --- After the evaluation loops, add this code to plot the v_t values ---
    # v_array = np.array(v)
    # # Reshape v_array assuming there are multiple batches: each batch contributes T iterations.
    # # This computes the average norm per iteration across batches.
    # v_avg = v_array.reshape(-1, T).mean(axis=0)
    
    # plt.figure(figsize=(6, 4))
    # plt.plot(range(T), v_avg, label="||v_t||", marker='o')
    # plt.xlabel("Iteration")
    # plt.ylabel("||v_t||")
    # plt.title("Norm of Learned Update v_t over Iterations")
    # plt.legend()
    # plt.grid(True)
    # plt.tight_layout()
    # plt.show()




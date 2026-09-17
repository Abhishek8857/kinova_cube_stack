import torch

# # Ensure CUDA is available if you want to use the exact same device
# device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

# # ==========================================
# # 1. METADATA & INDICES
# # ==========================================
# end_effector_index = 8
# finger_joint_index = 7
# controlled_joint_indices = [0, 1, 2, 3, 4, 5, 6, 7]

# # ==========================================
# # 2. JOINT POSITIONS
# # Shape: (4, 15) -> 4 environments, 15 joints each
# # ==========================================
# joint_positions = torch.tensor([
#     [-1.3162e-04,  5.7365e-05, -8.8378e-05,  8.1433e-05, -1.0774e-04,
#      -1.5693e-04,  2.7335e-05,  1.2631e-03,  1.7922e-03, -1.0768e-03,
#      -1.1066e-03, -8.3588e-03,  9.0759e-03, -8.1129e-03, -8.8949e-03],
#     [-1.3162e-04,  5.7365e-05, -8.8378e-05,  8.1433e-05, -1.0774e-04,
#      -1.5693e-04,  2.7335e-05,  1.2631e-03,  1.7922e-03, -1.0768e-03,
#      -1.1066e-03, -8.3588e-03,  9.0759e-03, -8.1129e-03, -8.8949e-03],
#     [-1.3162e-04,  5.7365e-05, -8.8378e-05,  8.1433e-05, -1.0774e-04,
#      -1.5693e-04,  2.7335e-05,  1.2631e-03,  1.7922e-03, -1.0768e-03,
#      -1.1066e-03, -8.3588e-03,  9.0759e-03, -8.1129e-03, -8.8949e-03],
#     [-1.3162e-04,  5.7365e-05, -8.8378e-05,  8.1433e-05, -1.0774e-04,
#      -1.5693e-04,  2.7335e-05,  1.2631e-03,  1.7922e-03, -1.0768e-03,
#      -1.1066e-03, -8.3588e-03,  9.0759e-03, -8.1129e-03, -8.8949e-03]
# ], device=device)

# # ==========================================
# # 3. SOFT JOINT POSITION LIMITS
# # Shape: (4, 15, 2) -> 4 environments, 15 joints, [min, max] limits
# # ==========================================
# inf = float('inf')
# soft_joint_limits = torch.tensor([
#     [[-inf,  inf], [-2.4100,  2.4100], [-inf,  inf], [-2.6600,  2.6600], [-inf,  inf],
#      [-2.2300,  2.2300], [-inf,  inf], [0.0000,  0.7854], [0.0000,  1.3090], [0.0000,  3.1416],
#      [0.0000,  3.1416], [-inf,  inf], [-inf,  inf], [-inf,  inf], [-inf,  inf]],

#     [[-inf,  inf], [-2.4100,  2.4100], [-inf,  inf], [-2.6600,  2.6600], [-inf,  inf],
#      [-2.2300,  2.2300], [-inf,  inf], [0.0000,  0.7854], [0.0000,  1.3090], [0.0000,  3.1416],
#      [0.0000,  3.1416], [-inf,  inf], [-inf,  inf], [-inf,  inf], [-inf,  inf]],

#     [[-inf,  inf], [-2.4100,  2.4100], [-inf,  inf], [-2.6600,  2.6600], [-inf,  inf],
#      [-2.2300,  2.2300], [-inf,  inf], [0.0000,  0.7854], [0.0000,  1.3090], [0.0000,  3.1416],
#      [0.0000,  3.1416], [-inf,  inf], [-inf,  inf], [-inf,  inf], [-inf,  inf]],

#     [[-inf,  inf], [-2.4100,  2.4100], [-inf,  inf], [-2.6600,  2.6600], [-inf,  inf],
#      [-2.2300,  2.2300], [-inf,  inf], [0.0000,  0.7854], [0.0000,  1.3090], [0.0000,  3.1416],
#      [0.0000,  3.1416], [-inf,  inf], [-inf,  inf], [-inf,  inf], [-inf,  inf]]
# ], device=device)

# # ==========================================
# # 4. CUBE DATA
# # Shape: (4, 7) -> 4 environments, [x, y, z, qx, qy, qz, qw]
# # ==========================================
# cube_data = torch.tensor([
#     [ 1.9500e+00, -1.5800e+00,  8.7796e-01,  1.0000e+00,  1.2278e-08,  0.0000e+00,  0.0000e+00],
#     [ 1.9500e+00,  1.4200e+00,  8.7796e-01,  1.0000e+00,  1.2278e-08,  0.0000e+00,  0.0000e+00],
#     [-1.0500e+00, -1.5800e+00,  8.7796e-01,  1.0000e+00,  1.2278e-08,  0.0000e+00,  0.0000e+00],
#     [-1.0500e+00,  1.4200e+00,  8.7796e-01,  1.0000e+00,  1.2278e-08,  0.0000e+00,  0.0000e+00]
# ], device=device)

# # Verify shapes
# # print("Joint Positions Shape:", joint_positions.shape)
# # print("Soft Joint Limits Shape:", soft_joint_limits.shape)
# # print("Cube Data Shape:", cube_data.shape)

# joint_positions_3d = torch.randn(4, 3, 15)

# # print(joint_positions_3d)
# # print(joint_positions_3d[:, :, 7])

# # Batch of 4 points in 3D space
# points = torch.tensor([
#     [1.0, 2.0, 3.0],   # point 0
#     [4.0, 5.0, 6.0],   # point 1
#     [7.0, 8.0, 9.0],   # point 2
#     [1.0, 1.0, 1.0]    # point 3
# ])

# # Norm along different dimensions:
# norm_dim0 = torch.norm(points, dim=0)   # Shape: (3,) - norm across batch dimension
# norm_dim1 = torch.norm(points, dim=1)   # Shape: (4,) - norm of each point's coordinates
# norm_dim_1 = torch.norm(points, dim=-1) # Same as dim=1 (last dimension)

# # print(f"dim=0: {norm_dim0}")   # [sqrt(1²+4²+7²+1²), sqrt(2²+5²+8²+1²), sqrt(3²+6²+9²+1²)]
# # print(f"dim=1: {norm_dim1}")   # [sqrt(1²+2²+3²), sqrt(4²+5²+6²), sqrt(7²+8²+9²), sqrt(1²+1²+1²)]
# # print(f"dim=-1: {norm_dim_1}") # Same as dim=1


# # Shape: (batch=4, timesteps=10, coordinates=3)
# trajectories = torch.randn(4, 10, 3)

# # Different dim options:
# norm_last = torch.norm(trajectories, dim=-1)     # Shape: (4, 10) - norm per point (removes coordinates)
# norm_middle = torch.norm(trajectories, dim=1)    # Shape: (4, 3) - norm across timesteps
# norm_first = torch.norm(trajectories, dim=0)     # Shape: (10, 3) - norm across batch

# # print(f"Original: {trajectories.shape}")
# # print(f"dim=-1 (per point): {norm_last.shape}")    # (4, 10)
# # print(f"dim=1 (per timestep): {norm_middle.shape}") # (4, 3)
# # print(f"dim=0 (per feature): {norm_first.shape}")   # (10, 3)

# # print(f"Original: {trajectories}")
# # print(f"dim=-1 (per point): {norm_last}")    # (4, 10)
# # print(f"dim=1 (per timestep): {norm_middle}") # (4, 3)
# # print(f"dim=0 (per feature): {norm_first}")   # (10, 3)

# a = 5
# b = 123

a = torch.tensor([0.1829, 0.1876, -0.1432, -0.2302])

print(a)
print(a.clamp(min=-0.1, max=0.1))
"""
Path finding maze/graph generator for HRM training.
"""

import numpy as np
import random
from collections import deque


class PathFindingGenerator:
    """Generate mazes and optimal paths for path finding tasks."""
    
    def __init__(self, grid_size=20):
        """
        Args:
            grid_size: Size of the grid (grid_size x grid_size)
        """
        self.grid_size = grid_size
    
    def generate_maze(self, complexity=0.75, density=0.75):
        """
        Generate a random maze using recursive backtracking.
        
        Args:
            complexity: Complexity of the maze (0-1)
            density: Density of walls (0-1)
            
        Returns:
            maze: 2D array where 0 = path, 1 = wall
        """
        # Start with all walls
        maze = np.ones((self.grid_size, self.grid_size), dtype=int)
        
        # Create paths using recursive backtracking
        def carve_path(x, y):
            maze[y, x] = 0
            directions = [(0, 2), (2, 0), (0, -2), (-2, 0)]
            random.shuffle(directions)
            
            for dx, dy in directions:
                nx, ny = x + dx, y + dy
                if 0 <= nx < self.grid_size and 0 <= ny < self.grid_size:
                    if maze[ny, nx] == 1:
                        maze[y + dy // 2, x + dx // 2] = 0
                        carve_path(nx, ny)
        
        # Start from (1, 1)
        carve_path(1, 1)
        
        # Add some random walls based on density
        num_walls = int(self.grid_size * self.grid_size * density * complexity)
        for _ in range(num_walls):
            x, y = random.randint(0, self.grid_size - 1), random.randint(0, self.grid_size - 1)
            if (x, y) != (1, 1) and (x, y) != (self.grid_size - 2, self.grid_size - 2):
                maze[y, x] = 1
        
        # Ensure start and end are paths
        maze[1, 1] = 0
        maze[self.grid_size - 2, self.grid_size - 2] = 0
        
        return maze
    
    def find_optimal_path(self, maze, start, end):
        """
        Find optimal path using BFS.
        
        Args:
            maze: 2D array representing the maze
            start: (x, y) start position
            end: (x, y) end position
            
        Returns:
            path: List of (x, y) coordinates representing the path
        """
        directions = [(0, 1), (1, 0), (0, -1), (-1, 0)]
        queue = deque([start])
        visited = {start: None}
        
        while queue:
            current = queue.popleft()
            
            if current == end:
                # Reconstruct path
                path = []
                while current is not None:
                    path.append(current)
                    current = visited[current]
                return path[::-1]
            
            for dx, dy in directions:
                nx, ny = current[0] + dx, current[1] + dy
                neighbor = (nx, ny)
                
                if (0 <= nx < self.grid_size and 0 <= ny < self.grid_size and
                    maze[ny, nx] == 0 and neighbor not in visited):
                    visited[neighbor] = current
                    queue.append(neighbor)
        
        return []  # No path found
    
    def generate_puzzle(self, complexity=0.75, density=0.75):
        """
        Generate a path finding puzzle.
        
        Args:
            complexity: Maze complexity
            density: Wall density
            
        Returns:
            maze: Maze grid
            path: Optimal path from start to end
            start: Start position
            end: End position
        """
        maze = self.generate_maze(complexity, density)
        start = (1, 1)
        end = (self.grid_size - 2, self.grid_size - 2)
        
        path = self.find_optimal_path(maze, start, end)
        
        return maze, path, start, end
    
    def create_path_grid(self, maze, path):
        """
        Create a grid with path marked.
        
        Args:
            maze: Original maze
            path: List of (x, y) coordinates
            
        Returns:
            path_grid: Grid with path marked (0 = empty, 1 = wall, 2 = path)
        """
        path_grid = maze.copy().astype(float)
        for x, y in path:
            path_grid[y, x] = 2.0
        return path_grid
    
    def grid_to_sequence(self, grid, start=None, end=None):
        """
        Convert grid to sequence format for HRM.
        
        Args:
            grid: 2D numpy array
            start: Optional start position
            end: Optional end position
            
        Returns:
            sequence: Flattened sequence [row, col, value] for each cell
        """
        sequence = []
        for i in range(self.grid_size):
            for j in range(self.grid_size):
                value = grid[i, j]
                # Add start/end markers if provided
                if start and (j, i) == start:
                    value = 3.0  # Start marker
                elif end and (j, i) == end:
                    value = 4.0  # End marker
                sequence.append([i, j, value])
        return np.array(sequence, dtype=np.float32)
    
    def sequence_to_grid(self, sequence):
        """Convert sequence back to grid format."""
        grid = np.zeros((self.grid_size, self.grid_size), dtype=float)
        for item in sequence:
            row, col, value = int(item[0]), int(item[1]), item[2]
            if 0 <= row < self.grid_size and 0 <= col < self.grid_size:
                grid[row, col] = value
        return grid


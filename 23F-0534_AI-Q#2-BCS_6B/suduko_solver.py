"""
Sudoku Solver using Constraint Satisfaction with AC-3 and Backtracking.

This module solves Sudoku puzzles using advanced constraint propagation
techniques combined with backtracking search.
"""

from typing import Dict, List, Set, Optional, Tuple
from pathlib import Path


class SudokuSolver:
    """Solves Sudoku puzzles using AC-3 constraint propagation and backtracking."""

    GRID_SIZE = 9
    SUBGRID_SIZE = 3
    EMPTY_CELL = 0
    VALID_VALUES = set(range(1, 10))

    def __init__(self):
        """Initialize solver with statistics tracking."""
        self.backtrack_calls = 0
        self.backtrack_failures = 0
        self.board: List[List[int]] = []
        self.domains: Dict[Tuple[int, int], List[int]] = {}

    def read_board(self, filename: str) -> List[List[int]]:
        """
        Read Sudoku board from a file.

        Args:
            filename: Path to file containing 9x9 grid of digits (0 for empty cells)

        Returns:
            2D list representing the board

        Raises:
            FileNotFoundError: If file doesn't exist
            ValueError: If file format is invalid
        """
        try:
            board = []
            with open(filename, 'r') as file:
                for line_num, line in enumerate(file, 1):
                    line = line.strip()
                    if not line or len(line) != self.GRID_SIZE:
                        raise ValueError(f"Line {line_num}: Invalid length")

                    row = [int(ch) for ch in line]
                    if not all(0 <= val <= 9 for val in row):
                        raise ValueError(f"Line {line_num}: Invalid values")
                    board.append(row)

            if len(board) != self.GRID_SIZE:
                raise ValueError(f"Expected {self.GRID_SIZE} rows, got {len(board)}")
            return board
        except FileNotFoundError:
            raise FileNotFoundError(f"Board file '{filename}' not found")

    def print_board(self, board: List[List[int]]) -> None:
        """
        Print Sudoku board in readable format with grid lines.

        Args:
            board: 2D list representing the Sudoku board
        """
        for i in range(self.GRID_SIZE):
            if i % self.SUBGRID_SIZE == 0 and i != 0:
                print("-" * 21)
            for j in range(self.GRID_SIZE):
                if j % self.SUBGRID_SIZE == 0 and j != 0:
                    print("|", end=" ")
                print(board[i][j], end=" ")
            print()

    def get_neighbors(self, row: int, col: int) -> List[Tuple[int, int]]:
        """
        Get all cells that share constraints with (row, col).

        Neighbors include: row, column, and 3x3 subgrid.

        Args:
            row: Row index
            col: Column index

        Returns:
            List of neighboring cell coordinates
        """
        neighbors = set()

        # Same row
        for j in range(self.GRID_SIZE):
            if j != col:
                neighbors.add((row, j))

        # Same column
        for i in range(self.GRID_SIZE):
            if i != row:
                neighbors.add((i, col))

        # Same 3x3 subgrid
        start_row = (row // self.SUBGRID_SIZE) * self.SUBGRID_SIZE
        start_col = (col // self.SUBGRID_SIZE) * self.SUBGRID_SIZE
        for i in range(start_row, start_row + self.SUBGRID_SIZE):
            for j in range(start_col, start_col + self.SUBGRID_SIZE):
                if i != row or j != col:
                    neighbors.add((i, j))

        return list(neighbors)

    def get_possible_values(self, row: int, col: int) -> List[int]:
        """
        Get valid values for a cell using current board state.

        Args:
            row: Row index
            col: Column index

        Returns:
            List of valid values (1-9) for the cell
        """
        if self.board[row][col] != self.EMPTY_CELL:
            return [self.board[row][col]]

        possible = set(self.VALID_VALUES)

        # Remove values in same row
        possible -= set(self.board[row])

        # Remove values in same column
        possible -= {self.board[i][col] for i in range(self.GRID_SIZE)}

        # Remove values in same subgrid
        start_row = (row // self.SUBGRID_SIZE) * self.SUBGRID_SIZE
        start_col = (col // self.SUBGRID_SIZE) * self.SUBGRID_SIZE
        for i in range(start_row, start_row + self.SUBGRID_SIZE):
            for j in range(start_col, start_col + self.SUBGRID_SIZE):
                possible.discard(self.board[i][j])

        return sorted(list(possible))

    def initialize_domains(self) -> None:
        """Initialize domains for all cells based on current board state."""
        self.domains = {}
        for i in range(self.GRID_SIZE):
            for j in range(self.GRID_SIZE):
                if self.board[i][j] == self.EMPTY_CELL:
                    self.domains[(i, j)] = self.get_possible_values(i, j)
                else:
                    self.domains[(i, j)] = [self.board[i][j]]

    def revise(self, var1: Tuple[int, int], var2: Tuple[int, int]) -> bool:
        """
        Remove values from var1's domain that have no valid assignment in var2.

        Args:
            var1: Cell to revise
            var2: Neighbor cell

        Returns:
            True if domain of var1 was revised, False otherwise
        """
        revised = False
        to_remove = []

        for value in self.domains[var1]:
            # Check if value has any compatible value in var2
            if not any(value != v for v in self.domains[var2]):
                to_remove.append(value)
                revised = True

        for value in to_remove:
            self.domains[var1].remove(value)

        return revised

    def ac3(self) -> bool:
        """
        Apply AC-3 constraint propagation algorithm.

        Returns:
            False if domain becomes empty (inconsistency), True otherwise
        """
        queue = []
        for i in range(self.GRID_SIZE):
            for j in range(self.GRID_SIZE):
                neighbors = self.get_neighbors(i, j)
                for neighbor in neighbors:
                    queue.append(((i, j), neighbor))

        while queue:
            var1, var2 = queue.pop(0)
            if self.revise(var1, var2):
                if len(self.domains[var1]) == 0:
                    return False
                neighbors = self.get_neighbors(var1[0], var1[1])
                for neighbor in neighbors:
                    if neighbor != var2:
                        queue.append((neighbor, var1))
        return True

    def forward_check(self, row: int, col: int, value: int) -> Optional[Dict]:
        """
        Check if assigning value to (row, col) maintains domain consistency.

        Args:
            row: Row index
            col: Column index
            value: Value to assign

        Returns:
            New domains if consistent, None if inconsistent
        """
        new_domains = {key: self.domains[key][:] for key in self.domains}
        new_domains[(row, col)] = [value]

        # Remove value from neighbors' domains
        neighbors = self.get_neighbors(row, col)
        for neighbor in neighbors:
            if self.board[neighbor[0]][neighbor[1]] == self.EMPTY_CELL:
                if value in new_domains[neighbor]:
                    new_domains[neighbor].remove(value)
                    if len(new_domains[neighbor]) == 0:
                        return None

        return new_domains

    def select_unassigned_variable(self) -> Optional[Tuple[int, int]]:
        """
        Select next unassigned cell using Minimum Remaining Values heuristic.

        Returns:
            Cell with fewest possible values, or None if all assigned
        """
        min_remaining = self.GRID_SIZE + 1
        best_cell = None

        for i in range(self.GRID_SIZE):
            for j in range(self.GRID_SIZE):
                if self.board[i][j] == self.EMPTY_CELL:
                    remaining = len(self.domains[(i, j)])
                    if remaining < min_remaining:
                        min_remaining = remaining
                        best_cell = (i, j)
                        if min_remaining == 1:
                            return best_cell

        return best_cell

    def backtrack(self) -> Optional[List[List[int]]]:
        """
        Solve using backtracking with constraint checking.

        Returns:
            Solved board if solution exists, None otherwise
        """
        self.backtrack_calls += 1

        var = self.select_unassigned_variable()
        if var is None:
            return self.board

        row, col = var
        possible_values = self.domains[(row, col)]

        for value in possible_values:
            self.board[row][col] = value
            new_domains = self.forward_check(row, col, value)

            if new_domains is not None:
                # Save current domains and replace with new ones
                old_domains = self.domains
                self.domains = new_domains

                if self.ac3():
                    result = self.backtrack()
                    if result is not None:
                        return result

                # Restore domains on backtrack
                self.domains = old_domains

            self.board[row][col] = self.EMPTY_CELL

        self.backtrack_failures += 1
        return None

    def solve(self, filename: str) -> Optional[List[List[int]]]:
        """
        Solve Sudoku from file and print statistics.

        Args:
            filename: Path to Sudoku puzzle file

        Returns:
            Solved board if solution exists, None otherwise
        """
        # Reset statistics
        self.backtrack_calls = 0
        self.backtrack_failures = 0

        print(f"Solving: {filename}")
        print("Initial board:")

        self.board = self.read_board(filename)
        self.print_board(self.board)
        print()

        self.initialize_domains()
        if not self.ac3():
            print("No solution found (initial propagation failed)")
            return None

        solution = self.backtrack()

        if solution is not None:
            print("Solution found:")
            self.print_board(solution)
            print()
            self._print_statistics()
            print("=" * 50)
            print()
            return solution
        else:
            print("No solution found")
            return None

    def _print_statistics(self) -> None:
        """Print solving statistics."""
        total_calls = self.backtrack_calls
        success_calls = total_calls - self.backtrack_failures

        print(f"Backtrack function calls: {total_calls}")
        print(f"Backtrack failures: {self.backtrack_failures}")

        if total_calls > 0:
            success_rate = (success_calls / total_calls) * 100
            print(f"Success rate: {success_rate:.1f}%")


def main():
    """Solve multiple Sudoku puzzles."""
    solver = SudokuSolver()

    puzzles = ["easy.txt", "medium.txt", "hard.txt", "veryhard.txt"]

    for puzzle in puzzles:
        try:
            solver.solve(puzzle)
        except FileNotFoundError as e:
            print(f"Error: {e}\n")


if __name__ == "__main__":
    main()
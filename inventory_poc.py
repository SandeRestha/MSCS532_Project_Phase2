import heapq
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple


@dataclass
class ProductRecord:
    """
    Represents a product stored in the inventory system.

    Attributes:
        product_id: Unique identifier for the product.
        name: Name of the product.
        price: Product price.
        quantity: Current stock quantity.
        category: Product category.
    """
    product_id: int
    name: str
    price: float
    quantity: int
    category: str

    def __repr__(self) -> str:
        return f"{self.name} (Qty: {self.quantity})"


class HashIndex:
    """
    Hash table used for fast product lookup by product ID.

    Uses Python's built-in dictionary, which provides average-case
    O(1) insertion, lookup, and update operations.
    """

    def __init__(self) -> None:
        self.table: Dict[int, ProductRecord] = {}

    def insert(self, product: ProductRecord) -> None:
        """Insert a product into the hash table."""
        self.table[product.product_id] = product

    def search(self, product_id: int) -> Optional[ProductRecord]:
        """Return the product matching the given product ID."""
        return self.table.get(product_id)

    def update_quantity(self, product_id: int, quantity: int) -> bool:
        """
        Update the quantity of a product.

        Returns:
            True if the product exists and was updated, otherwise False.
        """
        if product_id in self.table:
            self.table[product_id].quantity = quantity
            return True
        return False


class AVLNode:
    """
    Node for the category tree.

    This proof-of-concept stores products grouped by category.
    Each node holds:
        - key: category name
        - products: list of products in that category
        - left/right child references
        - height: reserved for future AVL balancing
    """

    def __init__(self, key: str, product: ProductRecord) -> None:
        self.key: str = key
        self.products: List[ProductRecord] = [product]
        self.left: Optional["AVLNode"] = None
        self.right: Optional["AVLNode"] = None
        self.height: int = 1


class AVLTree:
    """
    Simplified category tree used in the Phase 2 proof of concept.

    Note:
        This structure behaves like a binary search tree organized by
        category and includes a height field for future AVL expansion.
        Full balancing/rotations can be added in Phase 3.
    """

    def __init__(self) -> None:
        self.root: Optional[AVLNode] = None

    def insert(
        self,
        root: Optional[AVLNode],
        key: str,
        product: ProductRecord
    ) -> AVLNode:
        """
        Insert a product into the category tree.

        If the category already exists, append the product to that node.
        """
        if root is None:
            return AVLNode(key, product)

        if key < root.key:
            root.left = self.insert(root.left, key, product)
        elif key > root.key:
            root.right = self.insert(root.right, key, product)
        else:
            root.products.append(product)
            return root

        return root

    def search_category(
        self,
        root: Optional[AVLNode],
        key: str
    ) -> List[ProductRecord]:
        """Return all products belonging to the given category."""
        if root is None:
            return []

        if key < root.key:
            return self.search_category(root.left, key)
        if key > root.key:
            return self.search_category(root.right, key)
        return root.products


class ReorderHeap:
    """
    Priority queue for products that need restocking.

    Products with lower quantities are given higher priority.
    A product_id tiebreaker is included so heap ordering remains stable
    even when two products have the same quantity.
    """

    def __init__(self) -> None:
        self.heap: List[Tuple[int, int, ProductRecord]] = []

    def push(self, product: ProductRecord) -> None:
        """Insert a product into the reorder heap."""
        heapq.heappush(self.heap, (product.quantity, product.product_id, product))

    def pop(self) -> Optional[ProductRecord]:
        """Remove and return the highest-priority low-stock product."""
        if not self.heap:
            return None
        return heapq.heappop(self.heap)[2]

    def is_empty(self) -> bool:
        """Return True if the heap is empty."""
        return len(self.heap) == 0


class InventoryManager:
    """
    Main controller class for the inventory system.

    Coordinates:
        - HashIndex for fast product lookup
        - AVLTree for category organization
        - ReorderHeap for restocking priority
    """

    def __init__(self, reorder_threshold: int = 10) -> None:
        self.hash_index = HashIndex()
        self.category_tree = AVLTree()
        self.reorder_heap = ReorderHeap()
        self.reorder_threshold = reorder_threshold

    def add_product(self, product: ProductRecord) -> None:
        """
        Add a product to the system and synchronize all structures.
        """
        self.hash_index.insert(product)

        self.category_tree.root = self.category_tree.insert(
            self.category_tree.root,
            product.category,
            product
        )

        if product.quantity < self.reorder_threshold:
            self.reorder_heap.push(product)

    def get_product(self, product_id: int) -> Optional[ProductRecord]:
        """Retrieve a product by product ID."""
        return self.hash_index.search(product_id)

    def get_products_by_category(self, category: str) -> List[ProductRecord]:
        """Return all products belonging to the requested category."""
        return self.category_tree.search_category(self.category_tree.root, category)

    def update_quantity(self, product_id: int, quantity: int) -> bool:
        """
        Update a product's quantity.

        If the updated product falls below the reorder threshold, it is
        added to the reorder heap.

        Returns:
            True if the update succeeded, otherwise False.
        """
        updated = self.hash_index.update_quantity(product_id, quantity)
        if not updated:
            return False

        product = self.hash_index.search(product_id)
        if product and product.quantity < self.reorder_threshold:
            self.reorder_heap.push(product)

        return True


def run_test_cases() -> None:
    """
    Run Phase 2 proof-of-concept test cases and print results.
    """
    manager = InventoryManager(reorder_threshold=10)

    # Test data
    p1 = ProductRecord(1, "Laptop", 1200.00, 5, "Electronics")
    p2 = ProductRecord(2, "Headphones", 150.00, 20, "Electronics")
    p3 = ProductRecord(3, "Coffee Maker", 80.00, 3, "Home")

    # Insert products
    manager.add_product(p1)
    manager.add_product(p2)
    manager.add_product(p3)

    # -----------------------------
    # Test Case 1: Product Lookup
    # -----------------------------
    print("2.1 Test Case 1: Product Insertion and Lookup")
    lookup_result = manager.get_product(1)
    print("Expected Outcome: Product should be retrieved using the hash table.")
    print(f"Observed Result: {lookup_result}")
    print()

    # --------------------------------
    # Test Case 2: Category Retrieval
    # --------------------------------
    print("2.2 Test Case 2: Category-Based Retrieval")
    electronics_products = manager.get_products_by_category("Electronics")
    print("Expected Outcome: All Electronics products should be returned.")
    print(f"Observed Result: {electronics_products}")
    print()

    # -----------------------------------------
    # Test Case 3: Inventory Update/Restocking
    # -----------------------------------------
    print("2.3 Test Case 3: Inventory Update and Restocking")
    manager.update_quantity(2, 4)  # Headphones now below threshold
    next_reorder = manager.reorder_heap.pop()
    print("Expected Outcome: Low-stock items should enter the priority queue.")
    print(f"Observed Result: {next_reorder}")
    print()

    # -----------------------------
    # Example Output Section
    # -----------------------------
    print("2.4 Example Output")
    print(f"Product Lookup: {manager.get_product(1)}")
    print()
    print("Products in Electronics:")
    print(manager.get_products_by_category("Electronics"))
    print()
    print("Next Item to Reorder:")
    # Pop again to show another low-stock product if available
    print(manager.reorder_heap.pop())


if __name__ == "__main__":
    run_test_cases()
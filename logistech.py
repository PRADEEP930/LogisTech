"""
LogisTech 
Implements:
 - LogiMaster (Singleton)
 - StorageUnit (abstract)
 - StorageBin (comparable by capacity)
 - Package
 - ConveyorBelt (FIFO)
 - LoadingStack (LIFO) with rollback_load()
 - Best-fit bin selection using binary search (O(log N))
 - Cargo loader (backtracking for grouped/fragile bundles)
 - SQLite persistence for bin config and shipment_logs (safe writes)
"""

from __future__ import annotations
import sqlite3
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime
from typing import List, Optional, Tuple

# ------------------------
# Abstract base: StorageUnit
# ------------------------
class StorageUnit:
    def occupy_space(self, amount: int) -> bool:
        raise NotImplementedError

    def free_space(self) -> int:
        raise NotImplementedError

# ------------------------
# StorageBin
# ------------------------
@dataclass(order=True)
class StorageBin(StorageUnit):
    capacity: int
    bin_id: int = field(compare=False)
    location_code: str = field(default="", compare=False)
    used: int = field(default=0, compare=False)  # how much used

    def free_space(self) -> int:
        return self.capacity - self.used

    def occupy_space(self, amount: int) -> bool:
        if amount <= self.free_space():
            self.used += amount
            return True
        return False

    def release_space(self, amount: int) -> None:
        self.used = max(0, self.used - amount)

# ------------------------
# Package
# ------------------------
@dataclass
class Package:
    tracking_id: str
    size: int
    destination: str
    fragile_group: Optional[str] = None   # group id for backtracking bundles

# ------------------------
# ConveyorBelt (FIFO)
# ------------------------
class ConveyorBelt:
    def __init__(self):
        self.q = deque()

    def enqueue(self, pkg: Package):
        self.q.append(pkg)

    def dequeue(self) -> Optional[Package]:
        if self.q:
            return self.q.popleft()
        return None

    def __len__(self):
        return len(self.q)

# ------------------------
# LoadingStack (LIFO) with rollback
# ------------------------
class LoadingStack:
    def __init__(self):
        self.stack: List[Package] = []

    def push(self, pkg: Package):
        self.stack.append(pkg)

    def pop(self) -> Optional[Package]:
        if self.stack:
            return self.stack.pop()
        return None

    def peek(self) -> Optional[Package]:
        if self.stack:
            return self.stack[-1]
        return None

    def rollback_load(self, n: int) -> List[Package]:
        """
        Pop and return up to n items from top of stack (useful to undo a failed load).
        """
        removed = []
        for _ in range(n):
            if not self.stack:
                break
            removed.append(self.stack.pop())
        return removed

    def __len__(self):
        return len(self.stack)

# ------------------------
# Singleton LogiMaster
# ------------------------
class LogiMaster:
    _instance = None
    _lock = threading.Lock()

    def __new__(cls, db_path: str = "logistech.db"):
        with cls._lock:
            if cls._instance is None:
                cls._instance = super(LogiMaster, cls).__new__(cls)
                # Will call __init__ once
        return cls._instance

    def __init__(self, db_path: str = "logistech.db"):
        if hasattr(self, "_initialized") and self._initialized:
            return
        self._initialized = True
        self.db_path = db_path
        self.bin_inventory: List[StorageBin] = []  # sorted by capacity
        self.conveyor_queue = ConveyorBelt()
        self.loading_stack = LoadingStack()
        # Setup DB and load bins
        self._setup_db()
        self._load_bins_from_db()

    # -------------
    # Database methods
    # -------------
    def _setup_db(self):
        conn = sqlite3.connect(self.db_path, timeout=5)
        try:
            c = conn.cursor()
            c.execute("""
            CREATE TABLE IF NOT EXISTS bin_configuration (
                bin_id INTEGER PRIMARY KEY,
                capacity INTEGER NOT NULL,
                location_code TEXT,
                used INTEGER DEFAULT 0
            );
            """)
            c.execute("""
            CREATE TABLE IF NOT EXISTS shipment_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                tracking_id TEXT,
                bin_id INTEGER,
                timestamp DATETIME,
                status TEXT
            );
            """)
            conn.commit()
        finally:
            conn.close()

    def _load_bins_from_db(self):
        conn = sqlite3.connect(self.db_path)
        try:
            c = conn.cursor()
            c.execute("SELECT bin_id, capacity, location_code, used FROM bin_configuration ORDER BY capacity;")
            rows = c.fetchall()
            if not rows:
                # Create sample bins if none exist
                sample = [
                    (1, 5, "A1", 0),
                    (2, 10, "A2", 0),
                    (3, 15, "A3", 0),
                    (4, 50, "B1", 0),
                    (5, 100, "B2", 0),
                ]
                c.executemany("INSERT INTO bin_configuration(bin_id, capacity, location_code, used) VALUES (?,?,?,?);", sample)
                conn.commit()
                rows = sample
            self.bin_inventory = [StorageBin(bin_id=r[0], capacity=r[1], location_code=r[2], used=r[3]) for r in rows]
            # keep sorted by capacity
            self.bin_inventory.sort()
        finally:
            conn.close()

    def _persist_bin_state(self, bin_obj: StorageBin):
        """
        Persist single bin used value to DB inside a transaction.
        """
        conn = sqlite3.connect(self.db_path, timeout=5)
        try:
            c = conn.cursor()
            c.execute("BEGIN;")
            c.execute("UPDATE bin_configuration SET used = ? WHERE bin_id = ?;", (bin_obj.used, bin_obj.bin_id))
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _write_shipment_log(self, tracking_id: str, bin_id: int, status: str):
        conn = sqlite3.connect(self.db_path, timeout=5)
        try:
            c = conn.cursor()
            c.execute("BEGIN;")
            c.execute("INSERT INTO shipment_logs(tracking_id, bin_id, timestamp, status) VALUES (?, ?, ?, ?);",
                      (tracking_id, bin_id, datetime.utcnow().isoformat(), status))
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    # -------------
    # Binary Search Best-fit (O(log N))
    # -------------
    def find_best_fit_bin_index(self, package_size: int) -> Optional[int]:
        """
        Find the index of smallest bin with free_space >= package_size.
        Uses binary search on sorted bin_inventory by capacity.
        Returns None if not found.
        """
        lo = 0
        hi = len(self.bin_inventory) - 1
        result = None
        while lo <= hi:
            mid = (lo + hi) // 2
            if self.bin_inventory[mid].free_space() >= package_size:
                result = mid
                hi = mid - 1  # try to find smaller suitable bin
            else:
                lo = mid + 1
        return result

    def assign_package_to_bin(self, pkg: Package) -> bool:
        """
        Find best-fit bin and assign package.
        Ensures DB write; if DB write fails, revert bin assignment in memory.
        """
        idx = self.find_best_fit_bin_index(pkg.size)
        if idx is None:
            return False
        bin_obj = self.bin_inventory[idx]
        # occupy in-memory
        success = bin_obj.occupy_space(pkg.size)
        if not success:
            return False
        # persist to DB and write log in transaction-safe manner
        try:
            self._persist_bin_state(bin_obj)
            self._write_shipment_log(pkg.tracking_id, bin_obj.bin_id, "assigned_to_bin")
            return True
        except Exception as e:
            # revert in-memory change if DB fails
            bin_obj.release_space(pkg.size)
            print(f"[ERROR] DB write failed for {pkg.tracking_id} -> reverted in memory. Error: {e}")
            return False

    # -------------
    # Conveyor processor
    # -------------
    def process_next_on_conveyor(self) -> Tuple[Optional[Package], bool]:
        """
        Process next package: assign to bin and return package + success boolean.
        """
        pkg = self.conveyor_queue.dequeue()
        if not pkg:
            return None, False
        ok = self.assign_package_to_bin(pkg)
        return pkg, ok

    # -------------
    # Loading (stack) and rollback
    # -------------
    def load_package_onto_truck(self, pkg: Package):
        """
        Pushes a package onto loading stack and records a log.
        """
        self.loading_stack.push(pkg)
        try:
            self._write_shipment_log(pkg.tracking_id, -1, "loaded_on_truck")
        except Exception as e:
            # If db fails, rollback the push
            popped = self.loading_stack.pop()
            print(f"[ERROR] Failed to write load log: {e}. Rolled back {popped.tracking_id if popped else 'None'}")
            raise

    def rollback_load(self, n_items: int) -> List[Package]:
        removed = self.loading_stack.rollback_load(n_items)
        # optionally write rollback logs
        for p in removed:
            try:
                self._write_shipment_log(p.tracking_id, -1, "load_rollback")
            except Exception as e:
                print(f"[WARN] failed to log rollback for {p.tracking_id}: {e}")
        return removed

    # -------------
    # Cargo loader (backtracking)
    # -------------
    def can_fit_fragile_bundle(self, packages: List[Package], capacity: int) -> Optional[List[Package]]:
        """
        Given a list of packages (fragile group) attempt to choose a subset that fits exactly or within capacity.
        Returns the list chosen or None.
        This is subset-sum/backtracking; it tries to pick any combination that fits (not necessarily optimal),
        but will explore possibilities.
        """
        packages = sorted(packages, key=lambda p: p.size, reverse=True)  # heuristics: try big ones first

        result = []

        def backtrack(i, remaining):
            if remaining < 0:
                return False
            if i == len(packages):
                # success even if rem > 0; we just require fitting all in a chosen subset or all together?
                # For "must ship together" groups, caller should pass the group's full list and expect either all or none.
                return remaining >= 0
            # try include package[i]
            if packages[i].size <= remaining:
                result.append(packages[i])
                if backtrack(i + 1, remaining - packages[i].size):
                    return True
                result.pop()
            # try skip package[i]
            if backtrack(i + 1, remaining):
                return True
            return False

        ok = backtrack(0, capacity)
        if ok:
            return list(result)
        return None

    # -------------
    # Utility: show logs / bins
    # -------------
    def show_bins(self):
        print("Bins (sorted by capacity):")
        for b in self.bin_inventory:
            print(f"  Bin#{b.bin_id} cap={b.capacity} used={b.used} free={b.free_space()} loc={b.location_code}")

    def show_shipment_logs(self, limit: int = 50):
        conn = sqlite3.connect(self.db_path)
        try:
            c = conn.cursor()
            c.execute("SELECT tracking_id, bin_id, timestamp, status FROM shipment_logs ORDER BY id DESC LIMIT ?;", (limit,))
            rows = c.fetchall()
            print("Recent shipment_logs:")
            for r in rows:
                print(f"  {r}")
        finally:
            conn.close()

# ------------------------
# Example Demo / Tests
# ------------------------
def demo():
    master = LogiMaster()  # Singleton
    master.show_bins()

    # 1) singleton test
    other = LogiMaster()
    print("Singleton test:", "Same instance" if master is other else "Different!")

    # 2) Enqueue packages
    pkgs = [
        Package(tracking_id="T001", size=3, destination="X"),
        Package(tracking_id="T002", size=12, destination="Y"),  # should go to bin size 15
        Package(tracking_id="T003", size=50, destination="Z"),
        Package(tracking_id="T004", size=90, destination="Z"),
    ]
    for p in pkgs:
        master.conveyor_queue.enqueue(p)

    print("\nProcessing conveyor...")
    while len(master.conveyor_queue):
        pkg, ok = master.process_next_on_conveyor()
        print(f"Processed {pkg.tracking_id} size={pkg.size} -> assigned: {ok}")
    master.show_bins()
    master.show_shipment_logs(20)

    # 3) Loading stack and rollback demo
    print("\nLoading onto truck...")
    load_list = [Package("L001", 10, "A"), Package("L002", 20, "A"), Package("L003", 5, "A")]
    try:
        for p in load_list:
            master.load_package_onto_truck(p)
            print("Loaded", p.tracking_id)
        print("Simulating an error while loading L004 -> rolling back top 2")
        removed = master.rollback_load(2)
        print("Rolled back:", [r.tracking_id for r in removed])
    except Exception as ex:
        print("Load error:", ex)

    master.show_shipment_logs(50)

    # 4) Backtracking cargo loader (fragile bundles)
    print("\nBacktracking: fragile bundle fit test")
    fragile_group = [
        Package("F1", 30, "TRK"),
        Package("F2", 40, "TRK"),
        Package("F3", 35, "TRK"),
    ]
    truck_space = 70
    chosen = master.can_fit_fragile_bundle(fragile_group, truck_space)
    if chosen is None:
        print("Cannot fit these fragile items together into truck space", truck_space)
    else:
        print("Found subset to fit:", [c.tracking_id for c in chosen], "total_size=", sum(c.size for c in chosen))

    print("\nFinal bin & log state:")
    master.show_bins()
    master.show_shipment_logs(50)


if __name__ == "__main__":
    demo()

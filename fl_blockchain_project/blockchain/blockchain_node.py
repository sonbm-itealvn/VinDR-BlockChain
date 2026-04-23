import hashlib
import json
import time
from typing import List, Dict, Any
from config import get_logger, BLOCKCHAIN_DIFFICULTY, BLOCKCHAIN_VERIFY_UNCONFIRMED

logger = get_logger("Blockchain")

class Block:
    """Đại diện cho một khối trong chuỗi Blockchain."""
    def __init__(self, index: int, transactions: List[Dict[str, Any]], timestamp: float, previous_hash: str, nonce: int = 0):
        self.index = index
        self.transactions = transactions
        self.timestamp = timestamp
        self.previous_hash = previous_hash
        self.nonce = nonce
        # Tính hash khi khởi tạo - hash KHÔNG được lưu trong __dict__ trước khi compute
        self.hash = self.compute_hash()

    def compute_hash(self) -> str:
        """
        Tính toán mã SHA-256 cho khối.
        Fix: Loại bỏ trường 'hash' khỏi dict trước khi tính toán để tránh
        circular dependency (hash phụ thuộc vào chính nó).
        """
        block_data = {
            "index": self.index,
            "transactions": self.transactions,
            "timestamp": self.timestamp,
            "previous_hash": self.previous_hash,
            "nonce": self.nonce,
        }
        block_string = json.dumps(block_data, sort_keys=True)
        return hashlib.sha256(block_string.encode()).hexdigest()

class SimpleBlockchain:
    """Hệ thống Blockchain tối giản để quản lý các bản cập nhật mô hình FL."""
    def __init__(self, difficulty: int = BLOCKCHAIN_DIFFICULTY):
        self.unconfirmed_transactions: List[Dict[str, Any]] = []
        self.chain: List[Block] = []
        self.difficulty = difficulty
        self.create_genesis_block()

    def create_genesis_block(self) -> None:
        """Khởi tạo khối đầu tiên (Genesis Block)."""
        genesis_block = Block(0, [], time.time(), "0")
        self.chain.append(genesis_block)
        logger.info("Genesis block đã được tạo.")

    @property
    def last_block(self) -> Block:
        return self.chain[-1]

    def add_block(self, block: Block, proof: str) -> bool:
        """Thêm khối vào chuỗi sau khi xác thực Proof of Work."""
        previous_hash = self.last_block.hash
        if previous_hash != block.previous_hash:
            logger.warning("Từ chối block: previous_hash không khớp.")
            return False
        if not self.is_valid_proof(block, proof):
            logger.warning("Từ chối block: proof không hợp lệ.")
            return False
        block.hash = proof
        self.chain.append(block)
        return True

    def is_valid_proof(self, block: Block, block_hash: str) -> bool:
        """Kiểm tra xem hash có hợp lệ (thỏa mãn difficulty)."""
        return (block_hash.startswith('0' * self.difficulty) and 
                block_hash == block.compute_hash())

    def proof_of_work(self, block: Block) -> str:
        """Thuật toán Proof of Work."""
        block.nonce = 0
        computed_hash = block.compute_hash()
        while not computed_hash.startswith('0' * self.difficulty):
            block.nonce += 1
            computed_hash = block.compute_hash()
        return computed_hash

    def add_new_transaction(self, transaction: Dict[str, Any]) -> None:
        """Thêm giao dịch mới (chứa hash của model update)."""
        self.unconfirmed_transactions.append(transaction)
        logger.info(f"Giao dịch mới từ {transaction.get('client_id', 'N/A')} đã được thêm vào hàng đợi.")

    def mine(self) -> int:
        """Đóng gói các giao dịch vào khối mới và 'đào' (xác thực)."""
        if not self.unconfirmed_transactions:
            logger.warning("Không có giao dịch nào để đào.")
            return -1
        
        last_block = self.last_block
        new_block = Block(index=last_block.index + 1,
                          transactions=self.unconfirmed_transactions,
                          timestamp=time.time(),
                          previous_hash=last_block.hash)
        
        proof = self.proof_of_work(new_block)
        self.add_block(new_block, proof)
        self.unconfirmed_transactions = []
        logger.info(f"Block #{new_block.index} đã được đào thành công (nonce={new_block.nonce}).")
        return new_block.index

    def verify_model_update(self, client_id: str, model_hash: str) -> bool:
        """
        Kiểm tra xem bản cập nhật mô hình của client đã được ghi nhận chưa.
        
        Fix: Kiểm tra cả trong confirmed blocks VÀ unconfirmed_transactions
        để tránh race condition khi client submit trước khi block được mine.
        """
        # 1. Kiểm tra trong các block đã xác nhận
        for block in self.chain:
            for tx in block.transactions:
                if tx.get('client_id') == client_id and tx.get('model_hash') == model_hash:
                    logger.info(f"Xác thực thành công (confirmed block) cho client {client_id}")
                    return True
        
        # 2. Kiểm tra trong các giao dịch chưa xác nhận (pending)
        if BLOCKCHAIN_VERIFY_UNCONFIRMED:
            for tx in self.unconfirmed_transactions:
                if tx.get('client_id') == client_id and tx.get('model_hash') == model_hash:
                    logger.info(f"Xác thực thành công (unconfirmed tx) cho client {client_id}")
                    return True
        
        logger.warning(f"Không tìm thấy giao dịch cho client {client_id} với hash {model_hash[:16]}...")
        return False

    def mark_update_verified_by_hash(self, client_id: str, model_hash: str) -> bool:
        """Simple mode không lưu trạng thái verified riêng, trả về True để tương thích interface."""
        return self.verify_model_update(client_id, model_hash)

    def is_valid_chain(self) -> bool:
        """
        Xác thực toàn bộ chuỗi Blockchain.
        Kiểm tra tính liên tục của previous_hash và tính hợp lệ của mỗi block hash.
        """
        for i in range(1, len(self.chain)):
            current_block = self.chain[i]
            previous_block = self.chain[i - 1]
            
            # Kiểm tra hash của block hiện tại có hợp lệ
            if current_block.hash != current_block.compute_hash():
                logger.error(f"Block #{i} có hash không hợp lệ!")
                return False
            
            # Kiểm tra liên kết với block trước đó
            if current_block.previous_hash != previous_block.hash:
                logger.error(f"Block #{i} có previous_hash không khớp với block #{i-1}!")
                return False
        
        logger.info(f"Chuỗi blockchain hợp lệ ({len(self.chain)} blocks).")
        return True

    def get_chain_data(self) -> List[Dict[str, Any]]:
        """Xuất dữ liệu chuỗi blockchain dưới dạng serializable."""
        return [
            {
                "index": block.index,
                "transactions": block.transactions,
                "timestamp": block.timestamp,
                "previous_hash": block.previous_hash,
                "hash": block.hash,
                "nonce": block.nonce,
            }
            for block in self.chain
        ]

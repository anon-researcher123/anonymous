from short_term_memory import ShortTermMemory
from long_term_memory import LongTermMemory
from memory_retrieval import MemoryRetrieval

class Memory:
    def __init__(self, memory_path, persona=None):
        """
        Short-Term Memory, Long-Term Memory, Memory Retrieval을 통합하여 관리하는 클래스.
        """
        self.short_term_memory = ShortTermMemory(memory_path, persona=persona)
        self.long_term_memory = self.short_term_memory.long_term_memory
        self.memory_retrieval = MemoryRetrieval(memory_path, persona=persona)


    def add_to_memory(self, memory_type, description, timestamp):
        """
        새로운 기억을 추가한다.
        기존 코드와의 호환성을 유지하기 위해 memory_type을 추가.
        """
        self.short_term_memory.add_to_memory(memory_type, description, timestamp)

    def retrieve_memories(self, query, top_n=5):
        """
        기존 Memory의 retrieve_memories() 함수를 대체.
        MemoryRetrieval을 사용하여 단기 기억 + 장기 기억에서 관련 기억 검색.
        """
        return self.memory_retrieval.retrieve_top_memories(query)["top_10_retrieved"][:top_n]
    
    def retrieve_longterm_memories(self, query, top_n=5):
        return self.memory_retrieval.retrieve_top_memories(query)["long_term_retrieved"][:top_n]

    def calculate_importance(self, description):
        """
        기존 Memory의 calculate_importance()를 대체하여 poignancy 계산.
        """
        return self.short_term_memory.calculate_poignancy(description)

    def trigger_reflection(self, poignancy, emotion_score):
        """
        감정 점수와 중요도를 기반으로 Reflection을 트리거함.
        """
        self.short_term_memory.check_reflection_trigger(poignancy, emotion_score)

    def add_reflection(self, reflection_entry):
        self.long_term_memory.add_reflection(reflection_entry)

    def reset_chat_set(self):
        self.short_term_memory.reset_chat_set()



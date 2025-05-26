import os, json, json, json, json, json
import base64
from tqdm import tqdm
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
from user_model import Flier
from docs_ai import DocsAI

class ExtractORCInfo:
    def __init__(self, llm_model:str = 'gpt-4o'):
        self.llm_model = llm_model

    @staticmethod
    def load_md_prompt(file_path:Path, default:str=""):
        """Load a md file, return default value if file does not exist or invalid"""
        if file_path.exists():
            try:
                with file_path.open('r', encoding='utf-8') as f:
                    return f.read()
            except Exception as e:
                print(f"warning: {file_path} is not a valid md file")
        return default

    @staticmethod
    def encode_image(image_path:Path):
        with image_path.open('rb') as f:
            return base64.b64encode(f.read()).decode('utf-8')

    def process_image(self, image_path:Path) -> Flier:
        prompt_file_path = Path('prompt/flier_ocr.md')
        system_prompt = ExtractORCInfo.load_md_prompt(prompt_file_path)
        docs_ai = DocsAI(output_model=Flier, llm_model=self.llm_model)
        base64_image = ExtractORCInfo.encode_image(image_path)
        return docs_ai.run(system_prompt, base64_image=base64_image)

    def process_images_multithreading(
            self,
            input_dir: Path,
            *,
            max_workers_ratio: float = 0.7,
            dev:bool = True
    ):
        def collect_image_path()->list:
            return list(input_dir.glob("*.jpg"))

        def process_single_image(image_path:Path, model:str):
            processor = ExtractORCInfo()
            return processor.process_image(image_path)

        image_paths = collect_image_path()
        if dev:
            image_paths = image_paths[:4]

        results = []
        with ThreadPoolExecutor(max_workers=int(os.cpu_count() * max_workers_ratio)) as executor:
            futures = {
                executor.submit(process_single_image, image_path, self.llm_model): image_path
                for image_path in image_paths
            }

            for future in tqdm(as_completed(futures), total=len(image_paths), desc='Extracting info'):
                image_path = futures[future]
                try:
                    result = future.result()
                    results.extend(result.flier)
                except Exception as e:
                    print(f"Failed: {image_path}, {e}")
        
        output_path = input_dir / f"flier_extracted_result_{self.llm_model}.json"
        try:
            with output_path.open('w', encoding='utf-8') as f:
                json.dump([r.model_dump() for r in results], f, ensure_ascii=False, indent=4)
        except Exception as e:
            print(results) if dev else ''
            print(f'Error saving json, {e}')
            raise

if __name__ == '__main__':
    processor = ExtractORCInfo()
    input_dir = Path('tmp_output/items_flat')
    processor.process_images_multithreading(input_dir=input_dir, dev=False)

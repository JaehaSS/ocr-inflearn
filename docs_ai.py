import os
from openai import OpenAI, AzureOpenAI
from user_model import Flier
from dotenv import load_dotenv

load_dotenv()

class DocsAI:
    def __init__(self, output_model:Flier=Flier, llm_model:str='gpt-4o'):
        self.output_model = output_model
        self.llm_model = llm_model
        self.client = self._client()

    def _client(self):
        return AzureOpenAI(
            api_key=os.getenv('AOAI_API_KEY'),
            api_version=os.getenv('AOAI_API_VERSION'),
            azure_endpoint=os.getenv("AOAI_ENDPOINT")
        )
    def run(self, system_prompt:str, **kwargs) -> Flier:
        base64_image = kwargs.get('base64_image', None)
        if base64_image is None:
            raise ValueError('Not found base64_image')
        
        content = [
            {
                "type": "image_url",
                "image_url": {
                    "url": f"data:image/jpeg;base64, {base64_image}",
                    "detail":"high"
                }
            }
        ]

        response = self.client.beta.chat.completions.parse(
            model=self.llm_model,
            messages=[
                {
                    "role": "system",
                    "content": system_prompt
                },
                {
                    "role": "user",
                    "content": content
                }
            ],
            response_format=self.output_model,
            timeout=200

        )

        return self.output_model.model_validate_json(response.choices[0].message.content)
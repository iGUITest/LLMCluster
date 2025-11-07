import base64
from typing import Any, Dict, List, Optional, Tuple

from openai import OpenAI

client = OpenAI()


def query(
        user_msg_txt: str,
        user_msg_img: Optional[str] = None,
        system_msg: Optional[str] = None,
        context: Optional[List[Dict[str, Any]]] = None,
        model: str = "gpt-4o",
        max_token: int = 4096,
        local_img: bool = True,
) -> Tuple[List[Dict[str, Any]], int, int]:
    if user_msg_img is not None and local_img:
        user_msg_img = encode_image(user_msg_img)
        user_msg_img = f"data:image/jpeg;base64,{user_msg_img}"

    messages = [] if context is None else context
    if system_msg is not None and context is None:
        messages.append({"role": "system", "content": system_msg})
    if user_msg_img is None:
        messages.append({"role": "user", "content": user_msg_txt})
    else:
        messages.append({
            "role": "user",
            "content": [
                {"type": "text", "text": user_msg_txt},
                {"type": "image_url", "image_url": {"url": user_msg_img}}
            ]
        })
    response = client.chat.completions.create(
        model=model,
        messages=messages,
        temperature=0.0,
        max_tokens=max_token,
    )
    response_content = response.choices[0].message.content
    messages.append({"role": "assistant", "content": response_content})
    c_usage = response.usage.completion_tokens
    p_usage = response.usage.prompt_tokens
    return messages, p_usage, c_usage


# Function to encode the image
def encode_image(image_path: str) -> str:
    with open(image_path, "rb") as image_file:
        return base64.b64encode(image_file.read()).decode("utf-8")


if __name__ == "__main__":
    msg, _, _ = query(user_msg_txt="hello")
    print("Successful Query:")
    print(msg)

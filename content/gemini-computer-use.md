---
title: Using Gemini Computer Use via API
draft: false
tags:
  - python
  - gemini
  - ai
  - automation
  - computer-use
  - tutorial
date: 2026-01-26
---

# Using Gemini Computer Use via API

Google's Gemini 2.0 introduced groundbreaking **Computer Use** capabilities, allowing AI to interact directly with desktop environments through screenshots, mouse movements, and keyboard inputs. This guide demonstrates how to leverage this powerful feature via the Gemini API.

> [!info] What is Computer Use?
> Computer Use enables AI models to perceive and control desktop environments autonomously. The model can take screenshots, move the cursor, click, type, and navigate applications—essentially acting as a virtual desktop assistant.

## Overview

The Computer Use API allows Gemini to:
- 📸 Capture and analyze screenshots
- 🖱️ Control mouse movements and clicks
- ⌨️ Type text and keyboard shortcuts
- 🪟 Navigate between applications
- 🤖 Execute multi-step desktop automation tasks

## Prerequisites

Before getting started, ensure you have:

- [ ] Python 3.10 or higher
- [ ] Google Cloud account with Gemini API access
- [ ] Gemini API key from [Google AI Studio](https://aistudio.google.com/apikey)
- [ ] Desktop environment (Windows, macOS, or Linux)
- [ ] Basic understanding of [[async-python|async Python]]

## Installation & Setup

Install the required packages:

```bash
# Create and activate virtual environment
python -m venv gemini-env
source gemini-env/bin/activate  # Windows: gemini-env\Scripts\activate

# Install dependencies
pip install google-generativeai pillow pyautogui
pip install python-dotenv
```

> [!warning] Security Considerations
> Computer Use grants AI significant control over your desktop. Always:
> - Run in a sandboxed or test environment
> - Review AI actions before execution
> - Never run untrusted automation scripts
> - Secure your API keys properly

### Environment Configuration

Create a `.env` file:

```plaintext
GEMINI_API_KEY=your_api_key_here
```

## Basic Implementation

### Step 1: Initialize the Gemini Client

```python
import google.generativeai as genai
from dotenv import load_dotenv
import os

load_dotenv()

# Configure Gemini API
genai.configure(api_key=os.getenv("GEMINI_API_KEY"))

# Initialize model with computer use capabilities
model = genai.GenerativeModel(
    model_name="gemini-2.0-flash-exp",
    system_instruction="""You are a helpful desktop automation assistant.
    You can see the screen, move the mouse, click, and type.
    Always explain what you're about to do before taking action."""
)
```

### Step 2: Screen Capture Function

```python
from PIL import ImageGrab
import base64
from io import BytesIO

def capture_screenshot() -> str:
    """Capture current screen and return as base64 encoded string."""
    screenshot = ImageGrab.grab()
    
    # Convert to bytes
    buffer = BytesIO()
    screenshot.save(buffer, format="PNG")
    img_bytes = buffer.getvalue()
    
    # Encode as base64
    img_base64 = base64.b64encode(img_bytes).decode('utf-8')
    return img_base64

def create_image_part(base64_image: str) -> dict:
    """Create image part for Gemini API."""
    return {
        "mime_type": "image/png",
        "data": base64_image
    }
```

### Step 3: Computer Use Actions

```python
import pyautogui
import time

# Configure PyAutoGUI safety features
pyautogui.PAUSE = 0.5  # Pause between actions
pyautogui.FAILSAFE = True  # Move mouse to corner to abort

class ComputerController:
    """Wrapper for computer control actions."""
    
    @staticmethod
    def move_mouse(x: int, y: int, duration: float = 0.5):
        """Move mouse to coordinates."""
        pyautogui.moveTo(x, y, duration=duration)
    
    @staticmethod
    def click(x: int = None, y: int = None, clicks: int = 1, button: str = 'left'):
        """Click at position or current location."""
        if x is not None and y is not None:
            pyautogui.click(x, y, clicks=clicks, button=button)
        else:
            pyautogui.click(clicks=clicks, button=button)
    
    @staticmethod
    def type_text(text: str, interval: float = 0.05):
        """Type text with specified interval between keystrokes."""
        pyautogui.write(text, interval=interval)
    
    @staticmethod
    def press_key(key: str):
        """Press a keyboard key."""
        pyautogui.press(key)
    
    @staticmethod
    def hotkey(*keys):
        """Press keyboard hotkey combination."""
        pyautogui.hotkey(*keys)
    
    @staticmethod
    def get_screen_size():
        """Get screen dimensions."""
        return pyautogui.size()
```

### Step 4: Build the Computer Use Agent

```python
import json
from typing import Dict, Any

class GeminiComputerUseAgent:
    """Agent that uses Gemini to control desktop."""
    
    def __init__(self, model):
        self.model = model
        self.controller = ComputerController()
        self.chat = model.start_chat(history=[])
    
    def execute_task(self, task: str, max_steps: int = 10) -> str:
        """Execute a desktop automation task."""
        print(f"🎯 Task: {task}\n")
        
        for step in range(max_steps):
            # Capture current screen
            screenshot = capture_screenshot()
            
            # Create prompt with screenshot
            prompt = f"""Current screen is provided.
            Task: {task}
            Step {step + 1}/{max_steps}
            
            Analyze the screen and decide on the next action.
            Respond with JSON in this format:
            {{
                "thought": "what you observe and plan to do",
                "action": "mouse_move|click|type|hotkey|done",
                "parameters": {{}},
                "completed": false
            }}
            
            Actions:
            - mouse_move: {{"x": int, "y": int}}
            - click: {{"x": int, "y": int, "button": "left|right"}}
            - type: {{"text": "string to type"}}
            - hotkey: {{"keys": ["ctrl", "c"]}}
            - done: {{}} (when task is complete)
            """
            
            # Get AI response
            response = self.chat.send_message([
                prompt,
                create_image_part(screenshot)
            ])
            
            # Parse response
            try:
                action_data = self._parse_response(response.text)
                print(f"💭 Thought: {action_data['thought']}")
                
                # Execute action
                if action_data['action'] == 'done':
                    print("✅ Task completed!")
                    return "Task completed successfully"
                
                self._execute_action(action_data)
                time.sleep(1)  # Wait for action to complete
                
            except Exception as e:
                print(f"❌ Error: {e}")
                continue
        
        return "Task incomplete - max steps reached"
    
    def _parse_response(self, response_text: str) -> Dict[str, Any]:
        """Parse AI response to extract action."""
        # Remove markdown code blocks if present
        text = response_text.strip()
        if text.startswith("```json"):
            text = text[7:]
        if text.startswith("```"):
            text = text[3:]
        if text.endswith("```"):
            text = text[:-3]
        
        return json.loads(text.strip())
    
    def _execute_action(self, action_data: Dict[str, Any]):
        """Execute the specified action."""
        action = action_data['action']
        params = action_data['parameters']
        
        print(f"🎬 Action: {action} {params}")
        
        if action == 'mouse_move':
            self.controller.move_mouse(params['x'], params['y'])
        
        elif action == 'click':
            x = params.get('x')
            y = params.get('y')
            button = params.get('button', 'left')
            self.controller.click(x, y, button=button)
        
        elif action == 'type':
            self.controller.type_text(params['text'])
        
        elif action == 'hotkey':
            self.controller.hotkey(*params['keys'])
```

## Example Usage

### Example 1: Simple Desktop Task

```python
def main():
    load_dotenv()
    
    # Initialize agent
    model = genai.GenerativeModel(
        model_name="gemini-2.0-flash-exp",
        system_instruction="You are a desktop automation expert."
    )
    
    agent = GeminiComputerUseAgent(model)
    
    # Execute task
    task = "Open Notepad and type 'Hello from Gemini!'"
    result = agent.execute_task(task)
    print(f"\n📊 Result: {result}")

if __name__ == "__main__":
    main()
```

### Example 2: Web Automation

```python
# Task: Search for information on a website
task = """
1. Open a web browser
2. Navigate to wikipedia.org
3. Search for 'Artificial Intelligence'
4. Take a screenshot of the results
"""

agent = GeminiComputerUseAgent(model)
agent.execute_task(task, max_steps=15)
```

### Example 3: File Organization

```python
# Task: Organize files in a folder
task = """
Open File Explorer and navigate to the Downloads folder.
Create a new folder called 'Documents_2026'.
Select all PDF files and move them to the new folder.
"""

agent = GeminiComputerUseAgent(model)
agent.execute_task(task, max_steps=20)
```

## Advanced Features

### Visual Grounding

Gemini can identify UI elements precisely:

```python
def find_and_click_element(agent, element_description: str):
    """Find and click a UI element by description."""
    screenshot = capture_screenshot()
    
    prompt = f"""
    Find the {element_description} in this screenshot.
    Return the coordinates where I should click.
    
    Respond with JSON:
    {{
        "found": true/false,
        "x": int,
        "y": int,
        "confidence": "high|medium|low"
    }}
    """
    
    response = agent.chat.send_message([
        prompt,
        create_image_part(screenshot)
    ])
    
    data = json.loads(response.text)
    if data['found']:
        agent.controller.click(data['x'], data['y'])
        return True
    return False
```

### Multi-Monitor Support

```python
from screeninfo import get_monitors

def get_all_monitors():
    """Get information about all connected monitors."""
    monitors = get_monitors()
    return [
        {
            "id": i,
            "width": m.width,
            "height": m.height,
            "x": m.x,
            "y": m.y
        }
        for i, m in enumerate(monitors)
    ]

def capture_monitor(monitor_id: int):
    """Capture specific monitor."""
    monitors = get_monitors()
    m = monitors[monitor_id]
    
    screenshot = ImageGrab.grab(bbox=(m.x, m.y, m.x + m.width, m.y + m.height))
    return screenshot
```

### Safety Guardrails

```python
class SafeComputerController(ComputerController):
    """Computer controller with safety features."""
    
    def __init__(self, allowed_regions=None, forbidden_apps=None):
        super().__init__()
        self.allowed_regions = allowed_regions or []
        self.forbidden_apps = forbidden_apps or ['terminal', 'cmd', 'powershell']
    
    def click(self, x: int = None, y: int = None, **kwargs):
        """Click with region validation."""
        if self.allowed_regions and not self._in_allowed_region(x, y):
            raise ValueError(f"Click at ({x}, {y}) is outside allowed regions")
        
        super().click(x, y, **kwargs)
    
    def _in_allowed_region(self, x: int, y: int) -> bool:
        """Check if coordinates are in allowed region."""
        for region in self.allowed_regions:
            if (region['x1'] <= x <= region['x2'] and 
                region['y1'] <= y <= region['y2']):
                return True
        return False
```

## Performance & Cost Optimization

> [!tip] Optimization Strategies
> - **Screenshot Resolution**: Reduce image size to 720p or 1080p to save tokens
> - **Action Caching**: Cache common UI element locations
> - **Batch Operations**: Group multiple actions when possible
> - **Selective Capture**: Only capture relevant screen regions

### Cost Calculation

Computer Use with Gemini involves:

$$
\text{Cost per Step} = \text{Image Tokens} + \text{Text Tokens}
$$

For a 1080p screenshot (~2 million pixels):
- Image tokens: ~258 tokens
- Average text tokens per step: ~100-200 tokens
- **Total per step**: ~350-450 tokens

```python
def estimate_cost(steps: int, image_tokens: int = 258, text_tokens: int = 150):
    """Estimate API cost for automation task."""
    tokens_per_step = image_tokens + text_tokens
    total_tokens = tokens_per_step * steps
    
    # Gemini 2.0 pricing (example rates)
    cost_per_1k_tokens = 0.00015  # $0.15 per 1M tokens
    total_cost = (total_tokens / 1000) * cost_per_1k_tokens
    
    return {
        "steps": steps,
        "total_tokens": total_tokens,
        "estimated_cost_usd": total_cost
    }

# Example: 20-step automation task
print(estimate_cost(20))
# Output: {'steps': 20, 'total_tokens': 8160, 'estimated_cost_usd': 0.001224}
```

## Common Use Cases

### 1. Automated Testing
```python
# Test a web application's UI workflow
task = "Open the login page, enter test credentials, and verify dashboard loads"
```

### 2. Data Entry
```python
# Automate repetitive form filling
task = "Fill out the registration form with provided information"
```

### 3. Web Scraping
```python
# Navigate and extract information
task = "Search for recent AI news and save the top 5 article titles"
```

### 4. System Administration
```python
# Monitor and manage system resources
task = "Check Task Manager and close any application using more than 80% CPU"
```

## Limitations & Best Practices

> [!warning] Current Limitations
> - **Speed**: Each action requires a full vision-language model inference (~2-5 seconds)
> - **Accuracy**: UI element detection may fail on complex interfaces
> - **Context**: Limited to what's visible on screen at each step
> - **State**: No persistent memory between API calls (unless using chat history)

### Best Practices

1. **Start Simple**: Test with simple, single-application tasks first
2. **Add Delays**: Give applications time to respond between actions
3. **Error Handling**: Always implement retry logic and fallback strategies
4. **Human-in-Loop**: Use confirmation prompts for critical actions
5. **Logging**: Record all actions for debugging and audit trails

```python
import logging

# Configure detailed logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('computer_use.log'),
        logging.StreamHandler()
    ]
)
```

## Related Topics

- [[langchain|LangChain for RAG Systems]] - Combine Computer Use with document retrieval
- [[ai-agents|Building AI Agents]] - Create autonomous task executors
- [[prompt-engineering|Prompt Engineering]] - Craft better instructions for Computer Use
- [[vision-language-models|Vision-Language Models]] - Understanding multimodal AI

## Resources

- [Google AI Studio](https://aistudio.google.com/)
- [Gemini API Documentation](https://ai.google.dev/docs)
- [PyAutoGUI Documentation](https://pyautogui.readthedocs.io/)
- [Computer Use API Reference](https://ai.google.dev/api/computer-use)

## Security Checklist

- [ ] Run in isolated environment (VM or container)
- [ ] Implement rate limiting
- [ ] Add action confirmation for sensitive operations
- [ ] Log all actions with timestamps
- [ ] Use restricted system accounts
- [ ] Monitor API usage and costs
- [ ] Review AI decisions before critical actions
- [ ] Store API keys securely

---

> [!danger] Production Warning
> Computer Use is powerful but experimental. Do not deploy to production environments without extensive testing, security reviews, and human oversight mechanisms.

*Last updated: January 26, 2026*

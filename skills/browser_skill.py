# skills/browser_skill.py
import asyncio
import json
from typing import Any, Dict, Optional

import aiohttp
from bs4 import BeautifulSoup

from .base import Skill


class BrowserAnalysisSkill(Skill):
    """Skill to fetch and analyze DOM using Chrome DevTools Protocol (CDP)."""

    CDP_WS_URL = "ws://localhost:9222"
    CDP_HTTP_URL = "http://localhost:9222"

    @property
    def name(self) -> str:
        return "browser_analyze"

    @property
    def description(self) -> str:
        return "Analyzes rendered DOM via CDP and suggests optimal CSS selectors"

    async def execute(self, params: Dict[str, Any]) -> Dict[str, Any]:
        """Fetch and analyze page DOM via CDP for selector generation.
        
        Args:
            params: Dictionary containing 'url' and 'target' keys
            
        Returns:
            Dictionary with success status, suggested selectors, and page info
        """
        url = params.get("url")
        target_description = params.get("target")
        
        if not url:
            return {"success": False, "error": "URL is required"}
        if not target_description:
            return {"success": False, "error": "Target description is required"}

        try:
            # Get page info via CDP HTTP endpoint
            page_info = await self._get_page_info(url)
            if not page_info:
                return {
                    "success": False, 
                    "error": f"No page found with URL: {url}. Make sure Chrome/CDP is running with --remote-debugging-port=9222"
                }

            # Get the DOM via CDP WebSocket
            dom_html = await self._get_dom_via_cdp(page_info.get("webSocketDebuggerUrl", ""))
            
            if not dom_html:
                return {"success": False, "error": "Failed to retrieve DOM via CDP"}

            # Parse and analyze DOM
            soup = BeautifulSoup(dom_html, "html.parser")
            selectors = self._suggest_selectors(soup, target_description)

            return {
                "success": True,
                "suggested_selectors": selectors,
                "page_title": soup.title.string if soup.title else None,
                "cdp_page_id": page_info.get("id"),
            }
            
        except aiohttp.ClientError as e:
            return {
                "success": False, 
                "error": f"CDP connection error: {e}. Is Chrome running with --remote-debugging-port=9222?"
            }
        except asyncio.TimeoutError:
            return {
                "success": False, 
                "error": "CDP connection timed out. Check if Chrome is responsive."
            }
        except Exception as e:
            return {"success": False, "error": f"Unexpected error: {e}"}

    async def _get_page_info(self, target_url: str) -> Optional[Dict[str, Any]]:
        """Get page info from CDP HTTP endpoint.
        
        Args:
            target_url: URL of the page to find
            
        Returns:
            Page info dict with webSocketDebuggerUrl or None if not found
        """
        async with aiohttp.ClientSession() as session:
            async with session.get(
                f"{self.CDP_HTTP_URL}/json/list",
                timeout=aiohttp.ClientTimeout(total=5)
            ) as resp:
                if resp.status != 200:
                    raise aiohttp.ClientError(f"CDP HTTP endpoint returned {resp.status}")
                
                pages = await resp.json()
                
                # First: try exact URL match
                for page in pages:
                    if page.get("url") == target_url:
                        return page
                
                # Second: try URL starts with match
                for page in pages:
                    page_url = page.get("url", "")
                    if page_url.startswith(target_url) and page.get("type") == "page":
                        return page
                
                # Third: return first available page
                for page in pages:
                    if page.get("type") == "page":
                        return page
                        
                return None

    async def _get_dom_via_cdp(self, ws_url: str) -> Optional[str]:
        """Get the rendered DOM HTML via CDP WebSocket using aiohttp.
        
        Args:
            ws_url: WebSocket debugger URL for the page
            
        Returns:
            HTML content as string or None if failed
        """
        if not ws_url:
            return None
            
        session = aiohttp.ClientSession()
        try:
            async with session.ws_connect(
                ws_url, 
                timeout=aiohttp.ClientTimeout(total=10)
            ) as ws:
                # Enable DOM domain first
                await ws.send_str(json.dumps({
                    "id": 1,
                    "method": "DOM.enable"
                }))
                
                # Wait for DOM.enable response
                async for msg in ws:
                    if msg.type == aiohttp.WSMsgType.TEXT:
                        data = json.loads(msg.data)
                        if data.get("id") == 1:
                            break
                    elif msg.type == aiohttp.WSMsgType.ERROR:
                        raise Exception(f"WebSocket error: {msg.data}")
                
                # Get the document
                await ws.send_str(json.dumps({
                    "id": 2,
                    "method": "DOM.getDocument",
                    "params": {"depth": -1, "pierce": True}
                }))
                
                # Wait for document response
                document_result = None
                async for msg in ws:
                    if msg.type == aiohttp.WSMsgType.TEXT:
                        data = json.loads(msg.data)
                        if data.get("id") == 2:
                            if "error" in data:
                                raise Exception(f"CDP error: {data['error']}")
                            document_result = data.get("result", {}).get("root", {})
                            break
                    elif msg.type == aiohttp.WSMsgType.ERROR:
                        raise Exception(f"WebSocket error: {msg.data}")
                
                if not document_result:
                    return None
                
                # Try to get outer HTML of the document element
                doc_node_id = document_result.get("nodeId")
                if doc_node_id:
                    await ws.send_str(json.dumps({
                        "id": 3,
                        "method": "DOM.getOuterHTML",
                        "params": {"nodeId": doc_node_id}
                    }))
                    
                    async for msg in ws:
                        if msg.type == aiohttp.WSMsgType.TEXT:
                            data = json.loads(msg.data)
                            if data.get("id") == 3:
                                if "error" in data:
                                    # Fallback to reconstructing from DOM tree
                                    return self._reconstruct_html(document_result)
                                return data.get("result", {}).get("outerHTML")
                        elif msg.type == aiohttp.WSMsgType.ERROR:
                            break
                
                # Fallback: reconstruct HTML from DOM tree
                return self._reconstruct_html(document_result)
                
        finally:
            await session.close()

    def _reconstruct_html(self, node: Dict[str, Any]) -> str:
        """Reconstruct HTML from CDP DOM node structure.
        
        This is a fallback when DOM.getOuterHTML is not available.
        
        Args:
            node: CDP DOM node dict
            
        Returns:
            HTML string
        """
        node_type = node.get("nodeType")
        
        # Element node (1) or Document node (9)
        if node_type in [1, 9]:
            tag = node.get("localName", "html")
            attrs = ""
            
            # Build attributes string
            if "attributes" in node:
                attr_list = node["attributes"]
                for i in range(0, len(attr_list), 2):
                    if i + 1 < len(attr_list):
                        name, value = attr_list[i], attr_list[i + 1]
                        # Basic escaping for attribute values
                        escaped_value = value.replace('"', '&quot;')
                        attrs += f' {name}="{escaped_value}"'
            
            # Recursively process children
            children = node.get("children", [])
            inner_html = ""
            for child in children:
                inner_html += self._reconstruct_html(child)
            
            # Void elements don't have closing tags
            void_elements = {"area", "base", "br", "col", "embed", "hr", "img", 
                           "input", "link", "meta", "param", "source", "track", "wbr"}
            
            if tag in void_elements:
                return f"<{tag}{attrs}>"
            else:
                return f"<{tag}{attrs}>{inner_html}</{tag}>"
        
        # Text node (3)
        elif node_type == 3:
            value = node.get("nodeValue", "")
            # Basic HTML escaping
            return value.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
        
        # Comment node (8)
        elif node_type == 8:
            return f"<!--{node.get('nodeValue', '')}-->"
        
        return ""

    def _suggest_selectors(self, soup: BeautifulSoup, target: str) -> Dict[str, str]:
        """Suggest CSS selectors based on target description.
        
        Args:
            soup: Parsed BeautifulSoup DOM
            target: Target element description
            
        Returns:
            Dictionary mapping target to suggested selector
        """
        suggestions = {}
        target_lower = target.lower()
        
        # Button elements
        if "button" in target_lower or "btn" in target_lower:
            buttons = soup.find_all("button")
            buttons.extend(soup.find_all("a", class_=lambda x: x and "btn" in " ".join(x).lower()))
            buttons.extend(soup.find_all("input", type="button"))
            buttons.extend(soup.find_all("input", type="submit"))
            
            for btn in buttons:
                btn_text = btn.get_text(strip=True).lower()
                aria_label = (btn.get("aria-label", "")).lower()
                title = (btn.get("title", "")).lower()
                
                if any(word in btn_text or word in aria_label or word in title 
                       for word in target_lower.split() if len(word) > 2):
                    selector = self._build_selector(btn)
                    if selector:
                        suggestions[target] = selector
                        return suggestions
        
        # Input elements
        elif any(word in target_lower for word in ["input", "field", "textbox", "search", "text"]):
            inputs = soup.find_all("input")
            inputs.extend(soup.find_all("textarea"))
            
            for inp in inputs:
                placeholder = (inp.get("placeholder", "")).lower()
                name = (inp.get("name", "")).lower()
                aria_label = (inp.get("aria-label", "")).lower()
                input_id = (inp.get("id", "")).lower()
                input_type = inp.get("type", "text").lower()
                
                # Match by various attributes
                search_terms = [w for w in target_lower.split() if len(w) > 2]
                if any(word in placeholder or word in name or word in aria_label or word in input_id
                       for word in search_terms):
                    selector = self._build_selector(inp)
                    if selector:
                        suggestions[target] = selector
                        return suggestions
                
                # Match by input type
                if "search" in target_lower and input_type == "search":
                    suggestions[target] = self._build_selector(inp) or 'input[type="search"]'
                    return suggestions
                if "email" in target_lower and input_type == "email":
                    suggestions[target] = self._build_selector(inp) or 'input[type="email"]'
                    return suggestions
        
        # Link/anchor elements
        elif "link" in target_lower:
            links = soup.find_all("a")
            for link in links:
                link_text = link.get_text(strip=True).lower()
                aria_label = (link.get("aria-label", "")).lower()
                title = (link.get("title", "")).lower()
                
                if any(word in link_text or word in aria_label or word in title
                       for word in target_lower.split() if len(word) > 2):
                    selector = self._build_selector(link)
                    if selector:
                        suggestions[target] = selector
                        return suggestions
        
        # Form elements
        elif "form" in target_lower:
            forms = soup.find_all("form")
            for form in forms:
                selector = self._build_selector(form)
                if selector:
                    suggestions[target] = selector
                    return suggestions
        
        # Generic text-based search for any element
        if target not in suggestions:
            for tag in ["button", "a", "div", "span", "h1", "h2", "h3", "label", "p"]:
                elements = soup.find_all(tag, string=lambda text: text and target_lower in text.lower())
                if elements:
                    selector = self._build_selector(elements[0])
                    if selector:
                        suggestions[target] = selector
                        return suggestions
        
        return suggestions

    def _build_selector(self, element) -> Optional[str]:
        """Build a robust CSS selector for an element.
        
        Args:
            element: BeautifulSoup element
            
        Returns:
            CSS selector string or None
        """
        if not element or not element.name:
            return None
        
        tag = element.name
        
        # Priority 1: data-testid (best practice for testing)
        test_id = element.get("data-testid")
        if test_id:
            return f'[data-testid="{test_id}"]'
        
        # Priority 2: id (should be unique)
        elem_id = element.get("id")
        if elem_id:
            # Check for simple id without special characters
            if elem_id.isalnum() or all(c.isalnum() or c in '-_' for c in elem_id):
                return f"#{elem_id}"
            else:
                return f'[id="{elem_id}"]'
        
        # Priority 3: name attribute (common for form elements)
        name = element.get("name")
        if name:
            return f'{tag}[name="{name}"]'
        
        # Priority 4: class combination
        classes = element.get("class", [])
        if classes:
            # Filter out dynamic/hash classes
            stable_classes = [c for c in classes if not any(
                marker in c for marker in ['_', '-', 'css', 'scoped', 'hash']
            ) or len(c) < 20]  # Assume long classes might be hashed
            
            if stable_classes:
                class_selector = "".join(f".{c}" for c in stable_classes[:2])  # Limit to 2 classes
                return f"{tag}{class_selector}"
        
        # Priority 5: type attribute for inputs
        elem_type = element.get("type")
        if tag == "input" and elem_type:
            placeholder = element.get("placeholder", "")
            if placeholder:
                return f'{tag}[type="{elem_type}"][placeholder*="{placeholder[:20]}"]'
            return f'{tag}[type="{elem_type}"]'
        
        # Priority 6: text-based selector (for buttons, links)
        text = element.get_text(strip=True)
        if text and len(text) < 50:  # Avoid very long text selectors
            if tag in ["button", "a"]:
                return f'{tag}:has-text("{text}")'
            # For other elements, use attribute contains
            return f'{tag}:has-text("{text[:30]}")'
        
        # Fallback: just the tag
        return tag

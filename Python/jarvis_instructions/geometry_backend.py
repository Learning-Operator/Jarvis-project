"""Geometry has a separate provider and time budget from live conversation."""
import json
import os
from .backends import BackendError

class GeometryBackend:
    def __init__(self):
        requested=os.environ.get("JARVIS_GEOMETRY_PROVIDER","auto").lower()
        self.key=os.environ.get("JARVIS_GEOMETRY_OPENAI_KEY") or os.environ.get("OPENAI_API_KEY")
        self.provider=("openai" if self.key else "gemini") if requested=="auto" else requested
        self.timeout=float(os.environ.get("JARVIS_GEOMETRY_TIMEOUT","40"))
        if self.provider=="openai":
            if not self.key:raise BackendError("Set OPENAI_API_KEY to use the OpenAI geometry model.")
            self.name=os.environ.get("JARVIS_GEOMETRY_OPENAI_MODEL","gpt-5.6-luna")
        elif self.provider=="gemini":
            from jarvis_vision.llm_guidance import make_client
            self.client=make_client(model=os.environ.get("JARVIS_GEOMETRY_GEMINI_MODEL"),timeout=self.timeout,retries=0)
            self.name=self.client.model
        else:raise BackendError("JARVIS_GEOMETRY_PROVIDER must be auto, openai or gemini.")

    def complete(self,messages,schema):
        prefix=("Generate compact JSON. Use the smallest useful geometric abstraction of the actual "
            "task: primitive solids for rigid parts and simple planar faces for sheets. Do not "
            "tessellate primitives manually. State noncritical illustrative dimensions as assumptions. "
            "Do not demand dimensions just to draw an illustrative reference. Never guess critical "
            "fits, hardware limits or actual camera measurements.")
        messages=[{"role":"system","content":prefix}]+messages
        if self.provider=="gemini":
            from jarvis_vision.gemini import GeminiError,extract_text
            cfg={"temperature":0.2,"responseMimeType":"application/json","maxOutputTokens":8000}
            if self.name.startswith("gemini-3") and "flash" in self.name:cfg["thinkingConfig"]={"thinkingLevel":"LOW"}
            elif self.name.startswith("gemini-2.5") and "flash" in self.name:cfg["thinkingConfig"]={"thinkingBudget":512}
            body={"contents":[{"role":"user","parts":[{"text":"\n\n".join(
                f"{m['role']}: {m['content']}" for m in messages)+"\nReturn JSON."}]}],"generationConfig":cfg}
            try:return extract_text(self.client._post(body))
            except GeminiError as exc:
                if "time" in str(exc).lower() or "time" in exc.friendly().lower():
                    raise BackendError("The 3D model took too long to generate. Your project is saved; retry its 3D reference.") from None
                raise BackendError("3D generation: "+exc.friendly()) from None
        import requests
        base=os.environ.get("JARVIS_GEOMETRY_OPENAI_BASE_URL","https://api.openai.com/v1").rstrip("/")
        body={"model":self.name,"input":messages,"reasoning":{"effort":"none"},
              "text":{"format":{"type":"json_object"}},"max_output_tokens":8000,"store":False}
        try:
            response=requests.post(base+"/responses",headers={"Authorization":"Bearer "+self.key},
                json=body,timeout=(10,self.timeout))
        except requests.Timeout:
            raise BackendError("The 3D model took too long to generate. Your project is saved; retry its 3D reference.") from None
        except requests.RequestException:
            raise BackendError("Could not reach the OpenAI geometry service.") from None
        if not response.ok:
            try:detail=response.json().get("error",{}).get("message","")[:300]
            except ValueError:detail="Request rejected."
            raise BackendError(f"OpenAI geometry returned {response.status_code}: {detail}")
        result=response.json()
        text="".join(part.get("text","") for item in result.get("output",[])
            if item.get("type")=="message" for part in item.get("content",[])
            if part.get("type")=="output_text")
        if not text:raise BackendError("The geometry model returned no usable JSON.")
        return text


def make_geometry_backend():
    return GeometryBackend()

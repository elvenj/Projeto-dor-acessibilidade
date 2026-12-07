from typing import Literal

from pydantic import BaseModel, HttpUrl


class NavigationAction(BaseModel):
    type: Literal['navigate'] = 'navigate'
    destination_id: str
    url: HttpUrl

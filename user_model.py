from typing import Optional, Union, List
from pydantic import BaseModel

class Price(BaseModel):
    """Represents either a single price or original/discounted price"""
    original: Optional[str] = None
    discounted: Optional[str] = None

class Product(BaseModel):
    product_name: str
    sub_products: Optional[List[str]] = None
    brand: Optional[str] = None
    price: Union[str, Price, None] = None
    discount_info: Optional[str] = None
    discount_exclusion: Optional[List[str]] = None
    weight_dor_size: Optional[str] = None
    event_period: Optional[str] = None
    membership_discount: Optional[str] = None
    category: Optional[str] = None
    origin: Optional[str] = None
    description: Optional[List[str]] = None

class Flier(BaseModel):
    flier: List[Product]
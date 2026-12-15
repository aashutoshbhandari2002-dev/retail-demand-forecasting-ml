from fastapi import APIRouter

from backend.app.api.dependencies import RepositoryDep
from backend.app.schemas import InventoryRequest, InventoryResponse
from backend.app.services.inventory import recommend_orders

router = APIRouter(prefix="/inventory", tags=["inventory"])


@router.post("/recommendations", summary="Replenishment suggestions from your stock figures")
def recommendations(request: InventoryRequest, repository: RepositoryDep) -> InventoryResponse:
    return InventoryResponse(
        experiment_id=request.experiment_id,
        recommendations=recommend_orders(repository, request),
    )

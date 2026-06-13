from fastapi import HTTPException, status


def service_unavailable(detail: str = "Upstream service is unavailable.") -> HTTPException:
    return HTTPException(
        status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
        detail=detail,
    )


def internal_server_error(detail: str = "Internal server error.") -> HTTPException:
    return HTTPException(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        detail=detail,
    )

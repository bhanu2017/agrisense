from django.urls import path
from . import views

app_name = 'detector'
urlpatterns = [
    path('', views.index, name='index'),
    path('api/predict/', views.predict, name='predict'),
    path('api/health/', views.health, name='health'),
]

from django.urls import path

from . import views

urlpatterns = [
    path("", views.chef_view, name="chef"),
]
